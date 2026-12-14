import argparse
from collections import deque
import json
from pathlib import Path
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest
import zmq


DEPLOYMENT_DIR = Path(__file__).resolve().parents[3] / "scripts" / "deployment"
sys.path.insert(0, str(DEPLOYMENT_DIR))

from t2_gr00t_contract import (  # noqa: E402
    T2Gr00tObservationContract,
    resolve_t2_gr00t_observation_contract,
)
import t2_gr00t_token_adapter as token_adapter  # noqa: E402
from t2_gr00t_token_adapter import (  # noqa: E402
    STATE_PERIOD_NS,
    Adapter,
    CameraFrame,
    HandStateFrame,
    StateFrame,
    _action_chunk,
    _estimate_rtc_frozen_frames,
    _hand_observation_rows,
    _hand_state_frame,
    _resolve_rtc_mode,
)


@pytest.fixture
def camera_adapter(monkeypatch) -> Adapter:
    monkeypatch.setattr(token_adapter.time, "monotonic_ns", lambda: 3_000_000_000)
    adapter = object.__new__(Adapter)
    adapter.args = argparse.Namespace(prompt="test", require_hand_feedback=False)
    adapter.observation_contract = T2Gr00tObservationContract(
        state_delta_indices=(0,),
        state_keys=("joint_pos",),
        video_delta_indices=(0,),
        video_keys=("ego_view", "wrist_left", "wrist_right"),
        language_delta_indices=(0,),
        language_keys=("task",),
    )
    adapter._ensure_observation_contract = lambda: True
    adapter.states = deque([StateFrame(1, 100, 100, np.zeros(71), 3_000_000_000)])
    adapter.cameras = {key: deque() for key in adapter.observation_contract.video_keys}
    adapter.cameras["ego_view"].append(
        CameraFrame(np.full((2, 3, 3), 10, np.uint8), 100, 100, 3_000_000_000)
    )
    adapter.hand_states = {"left": deque(), "right": deque()}
    return adapter


def test_missing_wrists_use_black_placeholders_and_recover(camera_adapter, capsys) -> None:
    observation, _, _ = camera_adapter._observation()
    for key in ("wrist_left", "wrist_right"):
        np.testing.assert_array_equal(observation["video"][key], np.zeros((1, 1, 2, 3, 3)))
    assert "black placeholder" in capsys.readouterr().out

    for key in ("wrist_left", "wrist_right"):
        camera_adapter.cameras[key].append(
            CameraFrame(np.full((2, 3, 3), 20, np.uint8), 100, 100, 3_000_000_000)
        )
    observation, _, _ = camera_adapter._observation()
    assert np.all(observation["video"]["wrist_left"] == 20)
    assert "recovered" in capsys.readouterr().out


@pytest.mark.parametrize("key", ["wrist_left", "wrist_right"])
def test_stale_wrist_reuses_its_last_frame(camera_adapter, key, capsys) -> None:
    camera_adapter.cameras[key].append(
        CameraFrame(np.full((2, 3, 3), 42, np.uint8), 90, 90, 1_000_000_000)
    )
    observation, seq, _ = camera_adapter._observation()
    assert seq == 1
    assert np.all(observation["video"][key] == 42)
    assert f"{key}: last frame" in capsys.readouterr().out


def test_stale_state_or_ego_still_blocks(camera_adapter) -> None:
    camera_adapter.states[-1] = StateFrame(1, 100, 100, np.zeros(71), 1_000_000_000)
    assert camera_adapter._observation() is None
    camera_adapter.states[-1] = StateFrame(1, 100, 100, np.zeros(71), 3_000_000_000)
    camera_adapter.cameras["ego_view"].clear()
    assert camera_adapter._observation() is None
    camera_adapter.cameras["ego_view"].append(
        CameraFrame(np.zeros((2, 3, 3), np.uint8), 100, 100, 1_000_000_000)
    )
    assert camera_adapter._observation() is None


def test_stale_wrist_history_uses_last_frame_and_does_not_anchor_state(camera_adapter) -> None:
    camera_adapter.observation_contract = T2Gr00tObservationContract(
        state_delta_indices=(0,),
        state_keys=("joint_pos",),
        video_delta_indices=(-1, 0),
        video_keys=("wrist_left",),
        language_delta_indices=(0,),
        language_keys=("task",),
    )
    camera_adapter.states.append(StateFrame(2, 200, 200, np.ones(71), 3_000_000_000))
    camera_adapter.cameras["wrist_left"].extend(
        [
            CameraFrame(np.full((2, 3, 3), 5, np.uint8), 50, 50, 1_000_000_000),
            CameraFrame(np.full((2, 3, 3), 42, np.uint8), 90, 90, 1_000_000_000),
        ]
    )
    observation, seq, _ = camera_adapter._observation()
    assert seq == 2
    assert np.all(observation["video"]["wrist_left"] == 42)


def _contract() -> T2Gr00tObservationContract:
    return T2Gr00tObservationContract(
        state_delta_indices=(0,),
        state_keys=("hand_left_position", "hand_right_position"),
        video_delta_indices=(),
        video_keys=(),
        language_delta_indices=(0,),
        language_keys=("task",),
    )


def _hand(side: str, values: list[float]) -> HandStateFrame:
    vector = np.asarray(values, dtype=np.float32)
    return HandStateFrame(
        seq=1,
        received_ns=10,
        source_ns=10,
        side=side,
        position=vector,
        velocity=vector + 10,
        effort=vector + 20,
    )


def test_hand_observation_preserves_legacy_missing_feedback_fallback() -> None:
    histories = {"left": deque([_hand("left", [1, 2, 3, 4, 5, 6])]), "right": deque()}

    rows = _hand_observation_rows(_contract(), histories, anchor_ns=10)

    np.testing.assert_array_equal(rows["hand_left_position"], [[1, 2, 3, 4, 5, 6]])
    np.testing.assert_array_equal(rows["hand_right_position"], np.zeros((1, 6)))


def test_hand_observation_uses_measured_state_for_both_hands() -> None:
    histories = {
        "left": deque([_hand("left", [1, 2, 3, 4, 5, 6])]),
        "right": deque([_hand("right", [6, 5, 4, 3, 2, 1])]),
    }

    rows = _hand_observation_rows(_contract(), histories, anchor_ns=10)

    np.testing.assert_array_equal(rows["hand_left_position"], [[1, 2, 3, 4, 5, 6]])
    np.testing.assert_array_equal(rows["hand_right_position"], [[6, 5, 4, 3, 2, 1]])


def test_eg2_observation_uses_measured_opening_and_masks_unavailable_fields(camera_adapter):
    keys = ("gripper_left_position", "gripper_left_effort", "gripper_right_position")
    camera_adapter.observation_contract = resolve_t2_gr00t_observation_contract(
        {
            "state": {
                "delta_indices": [0],
                "modality_keys": keys,
                "validity_keys": {key: f"telemetry.{key}" for key in keys},
            },
            "language": {"delta_indices": [0], "modality_keys": ["task"]},
        }
    )
    camera_adapter.hand_states["left"].append(
        _hand_state_frame(
            {
                "seq": 1,
                "side": "left",
                "hand_type": "eg2",
                "joint_names": ["hand_left_gripper_joint"],
                "position": [485],
                "field_valid": {"velocity": False, "effort": False},
            }
        )
    )
    camera_adapter.hand_states["right"].append(_hand("right", [1, 2, 3, 4, 5, 6]))

    observation, _, _ = camera_adapter._observation()
    for key, value, valid in zip(keys, (485, 0, 0), (True, False, False), strict=True):
        np.testing.assert_array_equal(observation["state"][key], [[[value]]])
        np.testing.assert_array_equal(observation["state_validity"][key], [[[valid]]])

    camera_adapter.args.require_hand_feedback = True
    assert camera_adapter._observation() is None


def test_eg2_actions_require_two_scalar_chunks():
    action = {
        "motion_token": np.zeros((1, 40, 64)),
        "gripper_left": np.full((1, 40, 1), 123),
        "gripper_right": np.full((1, 40, 1), 456),
    }
    _, left, right = _action_chunk(action)
    np.testing.assert_array_equal(left, action["gripper_left"])
    np.testing.assert_array_equal(right, action["gripper_right"])
    with pytest.raises(ValueError, match="shape"):
        _action_chunk({**action, "gripper_left": np.zeros((1, 40, 6))})
    with pytest.raises(ValueError, match="both Revo2 and EG2"):
        _action_chunk({**action, "hand_left": np.zeros((1, 40, 6))})


def test_auto_rtc_selection_matches_training_metadata() -> None:
    assert _resolve_rtc_mode("auto", {"use_training_time_rtc": True}) == "training-time"
    assert _resolve_rtc_mode("auto", {"use_training_time_rtc": False}) == "bare"
    assert _resolve_rtc_mode("auto", {}) == "bare"


@pytest.mark.parametrize("metadata", [{}, {"use_training_time_rtc": False}, None])
def test_explicit_training_time_rtc_requires_training_metadata(metadata) -> None:
    with pytest.raises(ValueError, match="requires checkpoint metadata"):
        _resolve_rtc_mode("training-time", metadata)


def test_explicit_rtc_modes() -> None:
    metadata = {"use_training_time_rtc": True}

    assert _resolve_rtc_mode("training-time", metadata) == "training-time"
    assert _resolve_rtc_mode("bare", metadata) == "bare"
    assert _resolve_rtc_mode("off", metadata) == "off"


def test_adaptive_rtc_frozen_uses_rolling_median_and_observation_age() -> None:
    delays = deque([2 * STATE_PERIOD_NS, 8 * STATE_PERIOD_NS, 4 * STATE_PERIOD_NS])

    frozen, required = _estimate_rtc_frozen_frames(
        delays,
        observation_age_ns=STATE_PERIOD_NS,
        fallback_frames=4,
        overlap_frames=20,
    )

    assert (frozen, required) == (5, 5)


def test_adaptive_rtc_frozen_clips_required_prefix_to_eight_frames() -> None:
    frozen, required = _estimate_rtc_frozen_frames(
        deque([12 * STATE_PERIOD_NS]),
        observation_age_ns=0,
        fallback_frames=4,
        overlap_frames=20,
    )

    assert (frozen, required) == (8, 12)


def test_adaptive_rtc_frozen_respects_overlap_limit() -> None:
    frozen, required = _estimate_rtc_frozen_frames(
        deque([12 * STATE_PERIOD_NS]),
        observation_age_ns=0,
        fallback_frames=4,
        overlap_frames=6,
    )

    assert (frozen, required) == (5, 12)


def test_adaptive_rtc_frozen_uses_configured_fallback_without_samples() -> None:
    frozen, required = _estimate_rtc_frozen_frames(
        deque(),
        observation_age_ns=0,
        fallback_frames=3,
        overlap_frames=20,
    )

    assert (frozen, required) == (3, 3)


@pytest.mark.parametrize(
    ("delays_ns", "observation_age_ns", "expected"),
    [
        ([0], 0, (0, 0)),
        ([3 * STATE_PERIOD_NS, 4 * STATE_PERIOD_NS], 0, (4, 4)),
        ([4 * STATE_PERIOD_NS], 1, (5, 5)),
        ([8 * STATE_PERIOD_NS], 0, (8, 8)),
    ],
)
def test_adaptive_rtc_frozen_rounds_up_after_median(
    delays_ns: list[int], observation_age_ns: int, expected: tuple[int, int]
) -> None:
    assert (
        _estimate_rtc_frozen_frames(
            deque(delays_ns),
            observation_age_ns=observation_age_ns,
            fallback_frames=4,
            overlap_frames=20,
        )
        == expected
    )


def test_adaptive_rtc_frozen_drops_old_samples_from_window() -> None:
    delays = deque([12 * STATE_PERIOD_NS, 11 * STATE_PERIOD_NS, 10 * STATE_PERIOD_NS], maxlen=3)
    delays.extend([2 * STATE_PERIOD_NS, 3 * STATE_PERIOD_NS])

    frozen, required = _estimate_rtc_frozen_frames(
        delays,
        observation_age_ns=0,
        fallback_frames=4,
        overlap_frames=20,
    )

    assert (frozen, required) == (3, 3)


@pytest.fixture
def rtc_adapter() -> Adapter:
    adapter = object.__new__(Adapter)
    adapter.args = argparse.Namespace(
        rtc_mode="bare",
        rtc_frozen_mode="adaptive",
        rtc_frozen_frames=4,
        rtc_overlap_frames=20,
        rtc_ramp_rate=6.0,
    )
    adapter.states = deque()
    adapter.rtc_delays_ns = deque(maxlen=20)
    adapter.rtc_previous_normalized_action = np.arange(80, dtype=np.float32).reshape(1, 40, 2)
    adapter.rtc_previous_source_ns = 1_000_000_000_000_000_000
    return adapter


@pytest.mark.parametrize(
    ("mode", "expected_apply_ramp"), [("bare", True), ("training-time", False)]
)
def test_rtc_options_adapts_frozen_with_clock_safe_observation_age(
    rtc_adapter: Adapter,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    expected_apply_ramp: bool,
) -> None:
    rtc_adapter.args.rtc_mode = mode
    rtc_adapter.rtc_delays_ns.extend(
        [2 * STATE_PERIOD_NS, 3 * STATE_PERIOD_NS, 12 * STATE_PERIOD_NS]
    )
    source_ns = rtc_adapter.rtc_previous_source_ns + 2 * STATE_PERIOD_NS
    rtc_adapter.states.append(
        StateFrame(
            seq=1,
            received_wall_ns=0,
            source_wall_ns=source_ns + 2 * STATE_PERIOD_NS,
            row=np.zeros(71),
            received_monotonic_ns=9 * STATE_PERIOD_NS,
        )
    )
    monkeypatch.setattr(token_adapter.time, "monotonic_ns", lambda: 10 * STATE_PERIOD_NS)

    options = rtc_adapter._rtc_options(source_ns)

    assert options["rtc_frozen_steps"] == 6
    assert options["rtc_overlap_steps"] == 20
    assert options["rtc_ramp_rate"] == 6.0
    assert options["rtc_apply_ramp"] is expected_apply_ramp
    np.testing.assert_array_equal(
        options["rtc_previous_normalized_action"][:, 20:],
        rtc_adapter.rtc_previous_normalized_action[:, 2:22],
    )


def test_rtc_options_logs_clipping(rtc_adapter: Adapter, capsys: pytest.CaptureFixture) -> None:
    rtc_adapter.rtc_delays_ns.append(12 * STATE_PERIOD_NS)

    options = rtc_adapter._rtc_options(rtc_adapter.rtc_previous_source_ns)

    assert options["rtc_frozen_steps"] == 8
    assert "frozen=8 estimated=12 clipped=True" in capsys.readouterr().out


def test_fixed_rtc_options_ignores_latency_history(rtc_adapter: Adapter) -> None:
    rtc_adapter.args.rtc_frozen_mode = "fixed"
    rtc_adapter.rtc_delays_ns.append(12 * STATE_PERIOD_NS)

    options = rtc_adapter._rtc_options(rtc_adapter.rtc_previous_source_ns)

    assert options["rtc_frozen_steps"] == 4


def test_first_rtc_chunk_does_not_freeze_without_previous_action(rtc_adapter: Adapter) -> None:
    source_ns = rtc_adapter.rtc_previous_source_ns
    rtc_adapter.rtc_previous_normalized_action = None
    rtc_adapter.rtc_previous_source_ns = None

    assert rtc_adapter._rtc_options(source_ns) == {"return_normalized_action": True}


def test_state_session_restart_accepts_sequence_reset_and_clears_old_history(monkeypatch):
    adapter = object.__new__(Adapter)
    adapter.states = deque(
        [
            StateFrame(100, 1, 1, np.zeros(71), 1, 10, "old-session"),
        ]
    )
    adapter.initial_yaw_inverse = np.array([1.0, 0.0, 0.0, 0.0])
    adapter._retired_observation_sessions = deque(maxlen=16)
    adapter.cameras = {"ego_view": deque([object()]), "wrist_left": deque(), "wrist_right": deque()}
    adapter.hand_states = {"left": deque([object()]), "right": deque()}
    adapter.rtc_previous_normalized_action = np.ones((1, 40, 2))
    adapter.rtc_previous_source_ns = 10
    adapter.rtc_delays_ns = deque([1])
    adapter.sub = MagicMock()
    frame = {
        "protocol": "booster.t2.data.v3",
        "kind": "state",
        "seq": 1,
        "received_monotonic_ns": 20,
        "observation_session_id": "new-session",
        "received_wall_ns": 20,
        "source_wall_ns": 20,
        "joint_pos_control": [0] * 31,
        "joint_vel_control": [0] * 31,
        "rpy": [0] * 3,
        "gyro": [0] * 3,
    }
    adapter.sub.recv_multipart.side_effect = [
        [b"t2.state", json.dumps(frame).encode()],
        zmq.Again(),
    ]

    adapter._receive()

    assert [state.seq for state in adapter.states] == [1]
    assert adapter.states[0].observation_session_id == "new-session"
    assert not adapter.cameras["ego_view"]
    assert not adapter.hand_states["left"]
    assert adapter.rtc_previous_normalized_action is None
    assert list(adapter.rtc_delays_ns) == []


def test_old_observation_session_is_ignored_after_restart():
    adapter = object.__new__(Adapter)
    adapter.states = deque([StateFrame(1, 1, 1, np.zeros(71), 1, 20, "new-session")])
    adapter.initial_yaw_inverse = np.array([1.0, 0.0, 0.0, 0.0])
    adapter._retired_observation_sessions = deque(["old-session"], maxlen=16)
    adapter.cameras = {"ego_view": deque(), "wrist_left": deque(), "wrist_right": deque()}
    adapter.hand_states = {"left": deque(), "right": deque()}
    adapter.rtc_previous_normalized_action = None
    adapter.rtc_previous_source_ns = None
    adapter.rtc_delays_ns = deque()
    adapter.sub = MagicMock()
    frame = {
        "protocol": "booster.t2.data.v3",
        "kind": "state",
        "seq": 999,
        "received_monotonic_ns": 30,
        "observation_session_id": "old-session",
        "received_wall_ns": 30,
        "source_wall_ns": 30,
        "joint_pos_control": [0] * 31,
        "joint_vel_control": [0] * 31,
        "rpy": [0] * 3,
        "gyro": [0] * 3,
    }
    adapter.sub.recv_multipart.side_effect = [
        [b"t2.state", json.dumps(frame).encode()],
        zmq.Again(),
    ]

    adapter._receive()

    assert [state.seq for state in adapter.states] == [1]


def test_expired_rtc_chunk_resets_actions_but_keeps_latency_history(rtc_adapter: Adapter) -> None:
    rtc_adapter.rtc_delays_ns.append(3 * STATE_PERIOD_NS)
    source_ns = rtc_adapter.rtc_previous_source_ns + 40 * STATE_PERIOD_NS

    assert rtc_adapter._rtc_options(source_ns) == {"return_normalized_action": True}
    assert rtc_adapter.rtc_previous_normalized_action is None
    assert rtc_adapter.rtc_previous_source_ns is None
    assert list(rtc_adapter.rtc_delays_ns) == [3 * STATE_PERIOD_NS]


def test_rtc_off_does_not_condition_on_previous_actions(rtc_adapter: Adapter) -> None:
    rtc_adapter.args.rtc_mode = "off"

    assert rtc_adapter._rtc_options(rtc_adapter.rtc_previous_source_ns) == {}
