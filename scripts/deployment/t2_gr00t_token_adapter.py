#!/usr/bin/env python3
"""Run the video T2 GR00T policy and publish 64D motion-token chunks.

This process is intentionally a network adapter: it never publishes ROS
commands. The robot observation bridge publishes ``t2.state`` and
``t2.camera`` JSON frames; this process calls the normal GR00T PolicyServer and
publishes ``t2.motion_token`` for the robot-side decoder.
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
from dataclasses import asdict, dataclass
import json
import math
import os
import signal
from statistics import median
import sys
import threading
import time
from typing import Any
from urllib.parse import urlsplit

import cv2
from gr00t.policy.server_client import PolicyClient
import numpy as np
from t2_gr00t_contract import (
    CONTROL_TO_POLICY,
    DEFAULT_JOINT_POS_CONTROL,
    HAND_JOINT_NAMES,
    REVO2_HAND_JOINT_NAMES,
    T2_END_EFFECTOR_DIMS,
    T2_HAND_STATE_DIMS,
    T2_VIDEO_KEYS,
    T2Gr00tObservationContract,
    encode_token,
    make_t2_gr00t_observation,
    resolve_t2_gr00t_observation_contract,
    rotation_6d_from_quat_wxyz,
    yaw_quat_wxyz,
)
import zmq


STATE_DIM = 71
TOKEN_DIM = 64
ACTION_HORIZON = 40
STATE_PERIOD_NS = 20_000_000
RTC_MODES = ("auto", "off", "bare", "training-time")
DEFAULT_RTC_OVERLAP_FRAMES = 20
DEFAULT_RTC_FROZEN_FRAMES = 4
MAX_RTC_FROZEN_FRAMES = 8
DEFAULT_RTC_DELAY_WINDOW = 20
DEFAULT_RTC_RAMP_RATE = 6.0
MAX_RECEIVE_PACKETS = 512


@dataclass(frozen=True)
class StateFrame:
    seq: int
    received_wall_ns: int
    source_wall_ns: int
    row: np.ndarray
    received_monotonic_ns: int
    source_monotonic_ns: int = 0
    observation_session_id: str = ""
    bridge_received_wall_ns: int = 0


@dataclass(frozen=True)
class CameraFrame:
    image: np.ndarray
    received_ns: int
    source_ns: int
    received_monotonic_ns: int = 0


@dataclass(frozen=True)
class EncodedCameraFrame:
    frame: dict[str, Any]
    received_ns: int
    source_ns: int
    received_monotonic_ns: int


@dataclass
class ReceiveStats:
    packets: int = 0
    state_received: int = 0
    hand_received: int = 0
    camera_received: int = 0
    camera_decoded: int = 0
    camera_decode_attempts: int = 0
    camera_skipped: int = 0
    camera_decode_ms: float = 0.0
    budget_reached: bool = False
    background_dropped: int = 0
    background_pending: int = 0
    input_endpoint: str = ""


@dataclass(frozen=True)
class HandStateFrame:
    seq: int
    received_ns: int
    source_ns: int
    side: str
    position: np.ndarray
    velocity: np.ndarray
    effort: np.ndarray
    invalid_fields: frozenset[str] = frozenset()


def _finite(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32).reshape(shape)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def _decode_frame(payload: bytes) -> dict[str, Any]:
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid robot observation JSON") from exc
    if not isinstance(value, dict) or value.get("protocol") not in {
        "booster.t2.data.v1",
        "booster.t2.data.v2",
        "booster.t2.data.v3",
    }:
        raise ValueError("unsupported robot observation protocol")
    return value


def _rpy_to_quat_wxyz(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64) * 0.5
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    quat = np.asarray(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float32,
    )
    return quat / max(float(np.linalg.norm(quat)), 1.0e-8)


def _quat_mul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    value = np.asarray(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=np.float32,
    )
    return value / max(float(np.linalg.norm(value)), 1.0e-8)


def _state_row(
    frame: dict[str, Any], initial_yaw_inverse: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    joint_pos = _finite(frame.get("joint_pos_control"), (31,), "joint_pos_control")
    joint_vel = _finite(frame.get("joint_vel_control"), (31,), "joint_vel_control")
    rpy = _finite(frame.get("rpy"), (3,), "rpy")
    gyro = _finite(frame.get("gyro"), (3,), "gyro")
    quat = _rpy_to_quat_wxyz(rpy)
    if initial_yaw_inverse is None:
        yaw = yaw_quat_wxyz(quat)
        initial_yaw_inverse = yaw.copy()
        initial_yaw_inverse[1:] *= -1.0
    canonical = _quat_mul(initial_yaw_inverse, quat)
    row = np.concatenate(
        (
            joint_pos[CONTROL_TO_POLICY] - DEFAULT_JOINT_POS_CONTROL[CONTROL_TO_POLICY],
            joint_vel[CONTROL_TO_POLICY],
            rotation_6d_from_quat_wxyz(canonical),
            gyro,
        )
    ).astype(np.float32)
    return row, initial_yaw_inverse


def _jpeg_to_rgb(frame: dict[str, Any]) -> np.ndarray:
    encoded = frame.get("jpeg_b64")
    if not isinstance(encoded, str):
        raise ValueError("camera frame is missing jpeg_b64")
    image = cv2.imdecode(
        np.frombuffer(base64.b64decode(encoded, validate=True), np.uint8), cv2.IMREAD_COLOR
    )
    if image is None or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("camera JPEG could not be decoded as RGB")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _hand_state_frame(value: dict[str, Any], received_ns: int | None = None) -> HandStateFrame:
    side = str(value.get("side", "")).strip().lower()
    if side not in HAND_JOINT_NAMES:
        raise ValueError(f"hand state side must be left or right, got {side!r}")
    names = value.get("joint_names")
    hand_type = value.get("hand_type", "revo2")
    if hand_type == "eg2" and isinstance(names, list) and len(names) == 1:
        expected = names
    elif hand_type == "revo2" and isinstance(names, list) and len(names) == 6:
        expected = next(
            (
                profile[side]
                for profile in (HAND_JOINT_NAMES, REVO2_HAND_JOINT_NAMES)
                if set(names) == set(profile[side])
            ),
            None,
        )
    else:
        expected = None
    if not expected:
        raise ValueError(f"{side} hand state joint names do not match configured canonical names")
    order = [names.index(name) for name in expected]
    state_fields = ("position", "velocity", "effort")
    validity = value.get("field_valid", {})
    if not isinstance(validity, dict) or any(
        not isinstance(validity.get(field, True), bool) for field in state_fields
    ):
        raise ValueError("hand state field_valid must contain boolean flags")
    invalid_fields = frozenset(field for field in state_fields if not validity.get(field, True))
    fields = {
        field: np.zeros(len(expected), dtype=np.float32)
        if field in invalid_fields
        else _finite(value.get(field), (len(expected),), f"{side} {field}")[order]
        for field in state_fields
    }
    now_ns = time.time_ns() if received_ns is None else received_ns
    return HandStateFrame(
        seq=int(value["seq"]),
        received_ns=now_ns,
        source_ns=int(value.get("source_wall_ns", value.get("received_wall_ns", now_ns))),
        side=side,
        invalid_fields=invalid_fields,
        **fields,
    )


def _hand_observation_rows(
    contract: T2Gr00tObservationContract,
    histories: dict[str, deque[HandStateFrame]],
    *,
    anchor_ns: int,
    validity_rows: dict[str, np.ndarray] | None = None,
    missing_hands: set[str] | None = None,
) -> dict[str, np.ndarray]:
    """Align each hand stream to its latest available feedback without blocking."""

    if not contract.needs_hand_state:
        return {}
    required_streams = {
        (key.split("_")[1], T2_HAND_STATE_DIMS[key]) for key in contract.hand_state_keys
    }
    selected: dict[tuple[str, int], list[HandStateFrame]] = {}
    for side, dim in required_streams:
        ordered = [item for item in histories[side] if item.position.shape == (dim,)]
        samples = selected[(side, dim)] = []
        if missing_hands is not None and (not ordered or "position" in ordered[-1].invalid_fields):
            missing_hands.add(side)
        if not ordered:
            continue
        latest = ordered[-1]
        for offset in contract.state_delta_indices:
            if offset == 0:
                samples.append(latest)
                continue
            target_ns = int(anchor_ns + offset * STATE_PERIOD_NS)
            before = [item for item in ordered if item.source_ns <= target_ns]
            samples.append(before[-1] if before else latest)
    rows: dict[str, np.ndarray] = {}
    for key in contract.hand_state_keys:
        _, side, field = key.split("_", 2)
        dim = T2_HAND_STATE_DIMS[key]
        samples = selected[(side, dim)]
        rows[key] = (
            np.stack([getattr(sample, field) for sample in samples]).astype(np.float32, copy=False)
            if samples
            else np.zeros((len(contract.state_delta_indices), dim), dtype=np.float32)
        )
        if validity_rows is not None and key in contract.state_validity_keys:
            validity_rows[key] = np.asarray(
                [field not in sample.invalid_fields for sample in samples]
                if samples
                else [False] * len(contract.state_delta_indices),
                dtype=bool,
            )[None, :, None]
    return rows


def _action_chunk(action: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prefix = "gripper" if "gripper_left" in action or "gripper_right" in action else "hand"
    if prefix == "gripper" and ("hand_left" in action or "hand_right" in action):
        raise ValueError("Policy returned both Revo2 and EG2 actions")
    shape = (1, ACTION_HORIZON, T2_END_EFFECTOR_DIMS[prefix])
    left_key, right_key = f"{prefix}_left", f"{prefix}_right"
    left = np.asarray(action.get(left_key), dtype=np.float32)
    right = np.asarray(action.get(right_key), dtype=np.float32)
    if left.shape != shape or right.shape != shape:
        raise ValueError(f"{left_key} and {right_key} must have shape {shape}")
    return (
        _finite(action.get("motion_token"), (1, ACTION_HORIZON, TOKEN_DIM), "motion_token"),
        _finite(left, shape, left_key),
        _finite(right, shape, right_key),
    )


def _reference_chunk(action: dict[str, Any]) -> np.ndarray | None:
    """Return an optional 40x31 policy/control reference carried by a model."""
    value = action.get("motion_joint_pos")
    if value is None:
        return None
    reference = _finite(value, (1, ACTION_HORIZON, 31), "motion_joint_pos")[0]
    return reference[:, CONTROL_TO_POLICY.argsort()]


def _roll_normalized_action(
    normalized_action: np.ndarray,
    *,
    cursor: int,
    overlap_frames: int,
) -> np.ndarray:
    """Place the still-live tail of a previous chunk in the RTC prefix."""
    previous = np.asarray(normalized_action, dtype=np.float32)
    if (
        previous.ndim != 3
        or previous.shape[0] != 1
        or previous.shape[1] != ACTION_HORIZON
        or not np.all(np.isfinite(previous))
    ):
        raise ValueError(
            f"normalized_action must have shape [1, 40, D] and finite values, got {previous.shape}"
        )
    overlap = int(overlap_frames)
    if not 1 <= overlap < ACTION_HORIZON:
        raise ValueError(f"rtc_overlap_frames must be in [1, 39], got {overlap}")
    source_cursor = min(max(int(cursor), 0), ACTION_HORIZON - 1)
    source = previous[:, source_cursor : source_cursor + overlap]
    if source.shape[1] < overlap:
        source = np.concatenate(
            (source, np.repeat(source[:, -1:], overlap - source.shape[1], axis=1)), axis=1
        )
    rolling = np.zeros_like(previous)
    rolling[:, ACTION_HORIZON - overlap :] = source[:, :overlap]
    return rolling


def _normalized_action_info(info: dict[str, Any]) -> np.ndarray:
    value = np.asarray(info.get("normalized_action"), dtype=np.float32)
    if (
        value.ndim != 3
        or value.shape[0] != 1
        or value.shape[1] != ACTION_HORIZON
        or not np.all(np.isfinite(value))
    ):
        raise ValueError(
            "RTC policy response must include finite normalized_action with shape [1, 40, D], "
            f"got {value.shape}"
        )
    return value


def _resolve_rtc_mode(requested_mode: str, metadata: Any) -> str:
    """Resolve automatic RTC selection from checkpoint metadata."""
    trained_rtc = metadata.get("use_training_time_rtc") if isinstance(metadata, dict) else None
    if requested_mode == "training-time" and trained_rtc is not True:
        raise ValueError(
            "training-time RTC requires checkpoint metadata use_training_time_rtc=true; "
            "use auto or bare for a checkpoint without RTC training metadata"
        )
    if requested_mode != "auto":
        return requested_mode
    if trained_rtc is True:
        return "training-time"
    return "bare"


def _estimate_rtc_frozen_frames(
    delays_ns: deque[int],
    *,
    observation_age_ns: int,
    fallback_frames: int,
    overlap_frames: int,
) -> tuple[int, int]:
    """Return the capped frozen prefix and the estimated uncapped frame count."""
    if not 0 <= fallback_frames <= MAX_RTC_FROZEN_FRAMES:
        raise ValueError(f"fallback_frames must be in [0, 8], got {fallback_frames}")
    if not 1 <= overlap_frames < ACTION_HORIZON:
        raise ValueError(f"overlap_frames must be in [1, 39], got {overlap_frames}")
    delay_ns = median(delays_ns) if delays_ns else fallback_frames * STATE_PERIOD_NS
    required_frames = max(0, math.ceil((max(0, observation_age_ns) + delay_ns) / STATE_PERIOD_NS))
    return min(required_frames, MAX_RTC_FROZEN_FRAMES, overlap_frames - 1), required_frames


class Adapter:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.context = zmq.Context()
        self.receiver = None
        self.sub = None
        if getattr(args, "background_receive", True):
            from t2_observation_receiver import ObservationReceiver

            self.receiver = ObservationReceiver(
                args.robot_connect, getattr(args, "robot_inference_connect", None)
            )
        else:
            self.sub = self.context.socket(zmq.SUB)
            self.sub.setsockopt(zmq.RCVHWM, 128)
            self.sub.connect(args.robot_connect)
            self.sub.subscribe(b"t2.state")
            self.sub.subscribe(b"t2.camera")
            self.sub.subscribe(b"t2.feedback.hand")
        self.pub = self.context.socket(zmq.PUB)
        self.pub.setsockopt(zmq.SNDHWM, 4)
        self.pub.bind(f"tcp://*:{args.token_port}")
        self.control = self.context.socket(zmq.SUB)
        self.control.connect(args.control_connect)
        self.control.subscribe(args.control_topic.encode())
        self.policy = PolicyClient(
            args.policy_host, args.policy_port, timeout_ms=args.policy_timeout_ms
        )
        # LowState may arrive faster than 50 Hz. Retain enough raw packets to
        # reconstruct the longest T2 checkpoint history on the 50 Hz source-time grid.
        self.states: deque[StateFrame] = deque(maxlen=1024)
        self.initial_yaw_inverse: np.ndarray | None = None
        self._retired_observation_sessions: deque[str] = deque(maxlen=16)
        self.cameras: dict[str, deque[CameraFrame]] = {
            stream: deque(maxlen=128) for stream in T2_VIDEO_KEYS
        }
        self.hand_states: dict[str, deque[HandStateFrame]] = {
            "left": deque(maxlen=1024),
            "right": deque(maxlen=1024),
        }
        self.observation_contract: T2Gr00tObservationContract | None = None
        self.observation_contract_error: str | None = None
        self.rtc_previous_normalized_action: np.ndarray | None = None
        self.rtc_previous_source_ns: int | None = None
        self.rtc_delays_ns: deque[int] = deque(maxlen=args.rtc_delay_window)
        # Receivers reject revisions <= the last one, including across adapter restarts.
        self.revision = time.time_ns() // 1_000_000
        self.stop = False
        self.paused = False
        self.prompt_control = None
        self.robot_control = None
        self.hand_override = None
        self.web_server = None
        self.web_state = None
        if getattr(args, "web_port", 0):
            from t2_motion_token_web import (
                HandOverride,
                PromptControl,
                RobotStateMachineControl,
                T2MotionTokenWebServer,
                T2MotionTokenWebState,
            )

            self.prompt_control = PromptControl(args.prompt)
            robot_host = urlsplit(args.robot_connect).hostname
            if robot_host and ":" in robot_host:
                robot_host = f"[{robot_host}]"
            target_endpoint = args.web_token_target_endpoint or f"tcp://{robot_host}:5563"
            self.web_state = T2MotionTokenWebState(
                args.robot_connect,
                action_horizon=ACTION_HORIZON,
                token_target_endpoint=target_endpoint,
            )
            web_control_token = os.environ.get("T2_WEB_CONTROL_TOKEN", "")
            if os.environ.get("T2_WEB_HAND_OVERRIDE", "0") == "1":
                self.hand_override = HandOverride(
                    web_control_token,
                    os.environ.get("T2_WEB_HAND_LEFT_CLOSED", ""),
                    os.environ.get("T2_WEB_HAND_RIGHT_CLOSED", ""),
                )
            if web_control_token:
                control_endpoint = getattr(args, "web_control_connect", None)
                if not control_endpoint:
                    if not robot_host:
                        raise ValueError(
                            "--web-control-connect is required when --robot-connect has no host"
                        )
                    control_endpoint = (
                        f"tcp://{robot_host}:{getattr(args, 'web_control_port', 5566)}"
                    )
                self.robot_control = RobotStateMachineControl(
                    control_endpoint,
                    web_control_token,
                )
            deployment_controls = None
            selection_root = os.environ.get("T2_VLA_MODEL_SELECTION_ROOT")
            if selection_root:
                sys.path.insert(0, selection_root)
                from booster_deploy.data_collection.deployment_controls import VlaDeploymentControls

                deployment_controls = VlaDeploymentControls(selection_root)
            self.web_server = T2MotionTokenWebServer(
                bind=args.web_bind,
                port=args.web_port,
                state=self.web_state,
                prompt_control=self.prompt_control,
                robot_control=self.robot_control,
                hand_override=self.hand_override,
                title=args.web_title,
                deployment_controls=deployment_controls,
            )

        print(
            "[T2 GR00T] requested deployment RTC mode="
            f"{self.args.rtc_mode}; "
            "off=no previous-action conditioning, "
            "bare=runtime mask-weighted RTC, "
            "training-time=RTC-compatible checkpoint",
            flush=True,
        )

    def _reset_rtc_state(self, reason: str) -> None:
        if self.rtc_previous_normalized_action is not None:
            print(f"[T2 GR00T] reset RTC action history: {reason}", flush=True)
        self.rtc_previous_normalized_action = None
        self.rtc_previous_source_ns = None

    def _rtc_options(self, source_ns: int) -> dict[str, Any]:
        if self.args.rtc_mode == "off":
            return {}

        options: dict[str, Any] = {"return_normalized_action": True}
        previous = self.rtc_previous_normalized_action
        previous_source_ns = self.rtc_previous_source_ns
        if previous is None or previous_source_ns is None:
            return options

        cursor = max(0, int(source_ns - previous_source_ns) // STATE_PERIOD_NS)
        if cursor >= ACTION_HORIZON:
            self._reset_rtc_state("previous action chunk expired")
            return options

        if self.args.rtc_frozen_mode == "adaptive":
            observation_age_ns = 0
            if self.states:
                latest_state = self.states[-1]
                observation_age_ns = max(0, latest_state.source_wall_ns - source_ns) + max(
                    0, time.monotonic_ns() - latest_state.received_monotonic_ns
                )
            frozen_frames, required_frames = _estimate_rtc_frozen_frames(
                self.rtc_delays_ns,
                observation_age_ns=observation_age_ns,
                fallback_frames=self.args.rtc_frozen_frames,
                overlap_frames=self.args.rtc_overlap_frames,
            )
            print(
                f"[T2 GR00T] RTC frozen={frozen_frames} estimated={required_frames} "
                f"clipped={required_frames > frozen_frames} "
                f"delay_samples={len(self.rtc_delays_ns)}",
                flush=True,
            )
        else:
            frozen_frames = self.args.rtc_frozen_frames

        options.update(
            rtc_previous_normalized_action=_roll_normalized_action(
                previous,
                cursor=cursor,
                overlap_frames=self.args.rtc_overlap_frames,
            ),
            action_horizon=ACTION_HORIZON,
            rtc_overlap_steps=self.args.rtc_overlap_frames,
            rtc_frozen_steps=frozen_frames,
            rtc_ramp_rate=self.args.rtc_ramp_rate,
            rtc_apply_ramp=self.args.rtc_mode != "training-time",
        )
        return options

    def _decode_camera(self, stream: str, encoded: EncodedCameraFrame, stats: ReceiveStats) -> None:
        started_ns = time.monotonic_ns()
        stats.camera_decode_attempts += 1
        try:
            image = _jpeg_to_rgb(encoded.frame)
        finally:
            stats.camera_decode_ms += (time.monotonic_ns() - started_ns) / 1_000_000.0
        self.cameras[stream].append(
            CameraFrame(
                image=image,
                received_ns=encoded.received_ns,
                source_ns=encoded.source_ns,
                received_monotonic_ns=encoded.received_monotonic_ns,
            )
        )
        stats.camera_decoded += 1

    def _accept_state(self, frame: dict[str, Any], *, received=None) -> bool:
        """Store the state, returning whether the robot stream restarted."""
        seq = int(frame["seq"])
        session_id = frame.get("observation_session_id", "")
        source_monotonic_ns = int(frame.get("received_monotonic_ns", 0))
        bridge_wall_ns = int(frame.get("received_wall_ns", 0))
        if seq < 0 or source_monotonic_ns < 0 or not isinstance(session_id, str):
            raise ValueError("invalid state sequence, session or monotonic timestamp")
        if session_id and session_id in self._retired_observation_sessions:
            return False
        previous = self.states[-1] if self.states else None
        restarted = False
        if previous is not None:
            has_monotonic = source_monotonic_ns and previous.source_monotonic_ns
            newer = (
                source_monotonic_ns > previous.source_monotonic_ns
                if has_monotonic
                else bridge_wall_ns > previous.bridge_received_wall_ns
            )
            restarted = session_id != previous.observation_session_id or (
                not session_id and seq < previous.seq and newer
            )
            if not restarted and (seq <= previous.seq or (has_monotonic and not newer)):
                return False
        row, self.initial_yaw_inverse = _state_row(
            frame, None if restarted else self.initial_yaw_inverse
        )
        if restarted:
            if previous.observation_session_id:
                self._retired_observation_sessions.append(previous.observation_session_id)
            self.states.clear()
            for history in (*self.cameras.values(), *self.hand_states.values()):
                history.clear()
            self._reset_rtc_state("robot observation session restarted")
            self.rtc_delays_ns.clear()
            print(
                "[T2 GR00T] robot observation session restarted; waiting for fresh inputs",
                flush=True,
            )
        received_wall_ns = received.wall_ns if received is not None else time.time_ns()
        self.states.append(
            StateFrame(
                seq=seq,
                received_wall_ns=received_wall_ns,
                source_wall_ns=int(frame.get("source_wall_ns", bridge_wall_ns)) or received_wall_ns,
                row=row,
                received_monotonic_ns=(
                    received.monotonic_ns if received is not None else time.monotonic_ns()
                ),
                source_monotonic_ns=source_monotonic_ns,
                observation_session_id=session_id,
                bridge_received_wall_ns=bridge_wall_ns,
            )
        )
        return restarted

    def _receive(self) -> ReceiveStats:
        stats = ReceiveStats()
        contract = getattr(self, "observation_contract", None)
        coalesce = (
            getattr(getattr(self, "args", None), "coalesce_camera_frames", True)
            and contract is not None
            and tuple(contract.video_delta_indices) == (0,)
        )
        pending_cameras: dict[str, list[EncodedCameraFrame]] = {}
        receiver = getattr(self, "receiver", None)
        incoming = None
        if receiver is not None:
            items, stats.background_dropped = receiver.take(MAX_RECEIVE_PACKETS)
            stats.background_pending = getattr(receiver, "pending_count", 0)
            stats.input_endpoint = getattr(receiver, "active_endpoint", "")
            if stats.background_dropped:
                print(
                    f"[T2 GR00T] observation buffer overflow: dropped={stats.background_dropped}; "
                    "check source rate and observation freshness",
                    flush=True,
                )
            incoming = iter(items)
        while stats.packets < MAX_RECEIVE_PACKETS:
            received = None
            if incoming is not None:
                received = next(incoming, None)
                if received is None:
                    break
                topic, frame = received.topic, received.frame
            else:
                try:
                    parts = self.sub.recv_multipart(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                if len(parts) < 2:
                    stats.packets += 1
                    continue
                topic, payload = parts[0], parts[-1]
            stats.packets += 1
            try:
                if incoming is None:
                    frame = _decode_frame(payload)
                if topic == b"t2.state" and frame.get("kind") == "state":
                    stats.state_received += 1
                    if self._accept_state(frame, received=received):
                        pending_cameras.clear()
                elif topic == b"t2.camera" and frame.get("kind") == "camera":
                    stream = frame.get("stream", "ego_view")
                    if stream not in self.cameras:
                        raise ValueError(f"unsupported camera stream: {stream!r}")
                    camera_source_ns = int(
                        frame.get("source_wall_ns", frame.get("received_wall_ns", 0))
                    )
                    if camera_source_ns <= 0:
                        camera_source_ns = time.time_ns()
                    encoded = EncodedCameraFrame(
                        frame=frame,
                        received_ns=received.wall_ns if received is not None else time.time_ns(),
                        source_ns=camera_source_ns,
                        received_monotonic_ns=(
                            received.monotonic_ns if received is not None else time.monotonic_ns()
                        ),
                    )
                    stats.camera_received += 1
                    if coalesce:
                        pending_cameras.setdefault(stream, []).append(encoded)
                    else:
                        self._decode_camera(stream, encoded, stats)
                elif topic == b"t2.feedback.hand" and frame.get("kind") == "hand_state":
                    stats.hand_received += 1
                    hand = _hand_state_frame(
                        frame, received.wall_ns if received is not None else None
                    )
                    history = self.hand_states[hand.side]
                    if not history or hand.seq > history[-1].seq:
                        history.append(hand)
            except (ValueError, TypeError, KeyError, base64.binascii.Error, cv2.error) as exc:
                print(f"[T2 GR00T] dropped observation: {exc}", flush=True)
        for stream, frames in pending_cameras.items():
            for encoded in reversed(frames):
                try:
                    self._decode_camera(stream, encoded, stats)
                except (ValueError, TypeError, KeyError, base64.binascii.Error, cv2.error) as exc:
                    print(f"[T2 GR00T] dropped observation: {exc}", flush=True)
                else:
                    break
        stats.camera_skipped = stats.camera_received - stats.camera_decode_attempts
        stats.budget_reached = stats.packets == MAX_RECEIVE_PACKETS
        return stats

    def _receive_control(self) -> None:
        while True:
            try:
                parts = self.control.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                return
            try:
                if not parts:
                    continue
                value = json.loads(parts[-1])
                if not isinstance(value, dict):
                    continue
                if value.get("kind") == "policy_control" and value.get("event") == "pause_toggle":
                    paused = value.get("paused", not self.paused)
                    if not isinstance(paused, bool) or paused == self.paused:
                        continue
                    self._reset_rtc_state("robot control paused or resumed")
                    if self.hand_override is not None:
                        self.hand_override.set_paused(paused)
                    self.paused = paused
                    print(
                        f"[T2 GR00T] inference {'paused' if self.paused else 'resumed'} by robot Y",
                        flush=True,
                    )
            except (ValueError, TypeError, json.JSONDecodeError):
                continue

    def _ensure_observation_contract(self) -> bool:
        if self.observation_contract is not None:
            return True
        try:
            modality_config = self.policy.get_modality_config()
            contract = resolve_t2_gr00t_observation_contract(modality_config)
        except Exception as error:
            message = str(error)
            if message != self.observation_contract_error:
                print(
                    f"[T2 GR00T] waiting for compatible policy modality config: {message}",
                    flush=True,
                )
            self.observation_contract_error = message
            return False
        if self.args.rtc_mode in {"auto", "training-time"}:
            requested_mode = self.args.rtc_mode
            try:
                metadata = self.policy.get_policy_metadata()
            except RuntimeError as error:
                if requested_mode != "auto" or "unknown endpoint" not in str(error).lower():
                    raise
                self.args.rtc_mode = "bare"
                print(
                    "[T2 GR00T] policy metadata endpoint unavailable; "
                    "defaulting auto RTC to bare for upstream compatibility: "
                    f"{error}",
                    flush=True,
                )
            else:
                self.args.rtc_mode = _resolve_rtc_mode(requested_mode, metadata)
                print(
                    f"[T2 GR00T] {requested_mode} RTC resolved to "
                    f"{self.args.rtc_mode} from checkpoint metadata",
                    flush=True,
                )
        self.observation_contract = contract
        self.observation_contract_error = None
        receiver = getattr(self, "receiver", None)
        needs_history = any(
            offset != 0
            for offsets in (contract.state_delta_indices, contract.video_delta_indices)
            for offset in offsets
        )
        if receiver is not None and needs_history:
            receiver.require_history()
            self.states.clear()
            for history in (*self.cameras.values(), *self.hand_states.values()):
                history.clear()
        if self.web_state is not None:
            self.web_state.set_rtc_mode(self.args.rtc_mode)
        print(
            "[T2 GR00T] observation contract "
            f"state={contract.state_delta_indices} video={contract.video_delta_indices} "
            f"cameras={contract.video_keys} "
            f"language={contract.language_delta_indices}",
            flush=True,
        )
        return not (receiver is not None and needs_history)

    def _observation(self) -> tuple[dict[str, Any], int, int] | None:
        if not self.states or not self._ensure_observation_contract():
            return None
        assert self.observation_contract is not None
        contract = self.observation_contract
        now_ns = time.monotonic_ns()
        if now_ns - self.states[-1].received_monotonic_ns > 1_000_000_000:
            return None

        def fresh(camera: CameraFrame) -> bool:
            return (
                camera.received_monotonic_ns <= 0
                or now_ns - camera.received_monotonic_ns <= 1_000_000_000
            )

        if "ego_view" in contract.video_keys and (
            not self.cameras["ego_view"] or not fresh(self.cameras["ego_view"][-1])
        ):
            return None
        reference = next((history[-1].image for history in self.cameras.values() if history), None)
        if contract.needs_video and reference is None:
            return None
        degraded = tuple(
            (key, "last frame" if self.cameras[key] else "black placeholder")
            for key in contract.video_keys
            if key != "ego_view" and (not self.cameras[key] or not fresh(self.cameras[key][-1]))
        )
        if degraded != getattr(self, "_degraded_cameras", ()):
            self._degraded_cameras = degraded
            if degraded:
                details = ", ".join(f"{key}: {fallback}" for key, fallback in degraded)
                print(
                    f"[T2 GR00T] degraded camera input ({details}); inference continues", flush=True
                )
            else:
                print("[T2 GR00T] wrist camera streams recovered", flush=True)
        ordered = list(self.states)
        latest = ordered[-1]
        # Reconstruct the checkpoint's exact 50 Hz offsets on source time. If a
        # packet was dropped, hold the newest sample at or before the target;
        # before the ring buffer is full this naturally reproduces the loader's
        # boundary placeholder semantics.
        selected = []
        for offset in contract.state_delta_indices:
            target_ns = latest.source_wall_ns + offset * STATE_PERIOD_NS
            prior = [item for item in ordered if item.source_wall_ns <= target_ns]
            candidate = prior[-1] if prior else ordered[0]
            selected.append(candidate.row)
        hand_validity = {}
        missing_hands = set()
        hand_state_rows = _hand_observation_rows(
            contract,
            self.hand_states,
            anchor_ns=latest.source_wall_ns,
            validity_rows=hand_validity,
            missing_hands=missing_hands,
        )
        missing_hands = tuple(sorted(missing_hands))
        if missing_hands != getattr(self, "_missing_hand_feedback", None):
            self._missing_hand_feedback = missing_hands
            if missing_hands:
                behavior = (
                    "waiting for feedback before inference"
                    if getattr(self.args, "require_hand_feedback", False)
                    else "using zero-filled input; inference continues"
                )
                print(
                    f"[T2 GR00T] missing hand feedback: {', '.join(missing_hands)}; {behavior}",
                    flush=True,
                )
            elif contract.needs_hand_state:
                print("[T2 GR00T] both hand feedback streams available", flush=True)
        if missing_hands and getattr(self.args, "require_hand_feedback", False):
            return None
        video_rows = None
        if contract.needs_video:
            video_rows = {}
            for key in contract.video_keys:
                cameras = list(self.cameras[key])
                if not cameras:
                    video_rows[key] = np.stack(
                        [np.zeros_like(reference) for _ in contract.video_delta_indices], axis=0
                    )
                    continue
                if key != "ego_view" and not fresh(cameras[-1]):
                    video_rows[key] = np.stack(
                        [cameras[-1].image for _ in contract.video_delta_indices], axis=0
                    )
                    continue
                selected_images = []
                for offset in contract.video_delta_indices:
                    target_ns = latest.source_wall_ns + offset * STATE_PERIOD_NS
                    prior = [item for item in cameras if item.source_ns <= target_ns]
                    if offset == 0:
                        selected_images.append(cameras[-1].image)
                    else:
                        selected_images.append((prior[-1] if prior else cameras[0]).image)
                video_rows[key] = np.stack(selected_images, axis=0)
        observation = make_t2_gr00t_observation(
            contract,
            np.stack(selected, axis=0),
            self.args.prompt,
            video_rows=video_rows,
            hand_state_rows=hand_state_rows,
        )
        if hand_validity:
            observation["state_validity"] = hand_validity
        return observation, latest.seq, latest.source_wall_ns

    def run(self) -> None:
        if self.web_server is not None:
            threading.Thread(target=self.web_server.serve_forever, daemon=True).start()
        poller = zmq.Poller()
        receiver = getattr(self, "receiver", None)
        if receiver is not None:
            receiver.start()
        else:
            poller.register(self.sub, zmq.POLLIN)
        poller.register(self.control, zmq.POLLIN)
        interval = 1.0 / self.args.inference_hz if self.args.inference_hz > 0 else 0.0
        next_inference = 0.0
        poll_timeout_ms = 20
        last_published_ns = None
        next_timing_log = 0.0
        timing_log_interval_s = self.args.timing_log_interval_s
        try:
            while not self.stop:
                cycle_started_ns = time.monotonic_ns()
                if receiver is not None:
                    receiver.wait(poll_timeout_ms / 1000.0)
                    poller.poll(0)
                else:
                    poller.poll(poll_timeout_ms)
                receive_started_ns = time.monotonic_ns()
                poll_timeout_ms = 20
                receive_stats = self._receive()
                self._receive_control()
                received_ns = time.monotonic_ns()
                now = time.monotonic()
                if self.paused or now < next_inference:
                    continue
                next_inference = now + interval
                if self.prompt_control is not None:
                    requested_prompt = self.prompt_control.snapshot()["requested"]
                    if requested_prompt != self.args.prompt:
                        self.args.prompt = requested_prompt
                        self._reset_rtc_state("prompt changed")
                item = self._observation()
                if item is None:
                    continue
                observation, base_seq, base_source_ns = item
                base_state = next(state for state in reversed(self.states) if state.seq == base_seq)
                try:
                    started_ns = time.monotonic_ns()
                    sample_policy_timing = (
                        timing_log_interval_s > 0 and started_ns / 1e9 >= next_timing_log
                    )
                    options = self._rtc_options(base_source_ns)
                    options["return_timing"] = sample_policy_timing
                    action, info = self.policy.get_action(observation, options=options)
                    rpc_completed_ns = time.monotonic_ns()
                    latency_ms = (rpc_completed_ns - started_ns) / 1_000_000.0
                    token, left, right = _action_chunk(action)
                    reference = _reference_chunk(action)
                    if self.args.rtc_mode != "off":
                        self.rtc_previous_normalized_action = _normalized_action_info(info)
                        self.rtc_previous_source_ns = base_source_ns
                except Exception as exc:
                    if self.prompt_control is not None:
                        self.prompt_control.complete(self.args.prompt, str(exc))
                    print(f"[T2 GR00T] inference failed; no token published: {exc}", flush=True)
                    continue
                self.revision += 1
                prefix = "gripper" if left.shape[-1] == T2_END_EFFECTOR_DIMS["gripper"] else "hand"
                if self.hand_override is not None and prefix == "hand":
                    left, right = self.hand_override.apply(left, right)
                packet = encode_token(
                    revision=self.revision,
                    base_state_seq=base_seq,
                    created_ns=time.time_ns(),
                    prompt=self.args.prompt,
                    motion_token=token[0],
                    reference_joint_pos_control=reference,
                    observation_session_id=base_state.observation_session_id,
                    base_state_monotonic_ns=base_state.source_monotonic_ns,
                    **{f"{prefix}_left": left[0], f"{prefix}_right": right[0]},
                )
                self.pub.send_multipart(
                    [
                        self.args.token_topic.encode(),
                        packet,
                    ]
                )
                published_ns = time.monotonic_ns()
                timing_ms = {
                    "poll": (receive_started_ns - cycle_started_ns) / 1_000_000.0,
                    "receive": (received_ns - receive_started_ns) / 1_000_000.0,
                    "camera_decode": receive_stats.camera_decode_ms,
                    "observation": (started_ns - received_ns) / 1_000_000.0,
                    "rpc": latency_ms,
                    "publish": (published_ns - rpc_completed_ns) / 1_000_000.0,
                    "cycle": (published_ns - cycle_started_ns) / 1_000_000.0,
                }
                policy_timing = info.get("timing_ms", {})
                if isinstance(policy_timing, dict):
                    for stage, value in policy_timing.items():
                        if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
                            timing_ms[f"policy_{stage}"] = float(value)
                if last_published_ns is not None:
                    timing_ms["interval"] = (published_ns - last_published_ns) / 1_000_000.0
                last_published_ns = published_ns
                if self.args.rtc_mode != "off":
                    self.rtc_delays_ns.append(published_ns - started_ns)
                if self.prompt_control is not None:
                    self.prompt_control.complete(self.args.prompt)
                if self.web_state is not None:
                    self.web_state.record_vla_inference(
                        latency_ms=latency_ms,
                        rtc_mode=self.args.rtc_mode,
                        timing_ms=timing_ms,
                        input_stats=asdict(receive_stats),
                    )
                if sample_policy_timing:
                    stages = " ".join(f"{key}={value:.1f}" for key, value in timing_ms.items())
                    print(
                        f"[T2 GR00T] timing_ms {stages} "
                        f"cameras={receive_stats.camera_decoded}/{receive_stats.camera_received} "
                        f"skipped={receive_stats.camera_skipped} "
                        f"states={receive_stats.state_received} hands={receive_stats.hand_received} "
                        f"background_dropped={receive_stats.background_dropped} "
                        f"background_pending={receive_stats.background_pending} "
                        f"input={receive_stats.input_endpoint or getattr(self.args, 'robot_connect', 'unknown')} "
                        f"receive_budget_reached={receive_stats.budget_reached}",
                        flush=True,
                    )
                    runtime = info.get("runtime")
                    if runtime:
                        print(f"[T2 GR00T] runtime {runtime}", flush=True)
                    next_timing_log = published_ns / 1e9 + timing_log_interval_s
                print(f"[T2 GR00T] revision={self.revision} base_state_seq={base_seq}", flush=True)
                if interval == 0.0:
                    poll_timeout_ms = 0
        finally:
            if self.web_server is not None:
                self.web_server.stopping.set()
                self.web_server.httpd.shutdown()
            if self.robot_control is not None:
                self.robot_control.close()
            if self.web_state is not None:
                self.web_state.close()
            self.policy.close()
            if receiver is not None:
                receiver.close()
            if self.sub is not None:
                self.sub.close(0)
            self.control.close(0)
            self.pub.close(0)
            self.context.term()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot-connect",
        required=True,
        help="robot observation bridge endpoint, e.g. tcp://T2:5560",
    )
    parser.add_argument("--token-port", type=int, default=5562)
    parser.add_argument("--opencv-threads", type=int, default=1)
    parser.add_argument(
        "--robot-inference-connect",
        help="prefer a sampled inference channel; fall back to --robot-connect at startup",
    )
    parser.add_argument(
        "--background-receive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="receive and parse observations during inference (default: enabled)",
    )
    parser.add_argument(
        "--control-connect",
        required=True,
        help="Robot policy-control endpoint, e.g. tcp://ROBOT:5565",
    )
    parser.add_argument("--control-topic", default="policy_control")
    parser.add_argument("--token-topic", default="t2.motion_token")
    parser.add_argument("--policy-host", default="127.0.0.1")
    parser.add_argument("--policy-port", type=int, default=5555)
    parser.add_argument("--policy-timeout-ms", type=int, default=15000)
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--web-port", type=int, default=0, help="integrated live dashboard port; 0 disables"
    )
    parser.add_argument("--web-bind", default="0.0.0.0")
    parser.add_argument("--web-title", default="T2 GR00T Token Monitor")
    parser.add_argument(
        "--web-control-connect",
        default=None,
        help="authenticated robot state-machine endpoint; default tcp://ROBOT:5566",
    )
    parser.add_argument(
        "--web-control-port",
        type=int,
        default=5566,
        help="robot state-machine control port used when --web-control-connect is omitted",
    )
    parser.add_argument(
        "--web-token-target-endpoint", help="decoded-target telemetry; default tcp://ROBOT:5563"
    )
    parser.add_argument(
        "--inference-hz",
        type=float,
        default=0.0,
        help="optional inference frequency cap; 0 runs as fast as possible (default)",
    )
    parser.add_argument("--camera-timeout-s", type=float, default=2.0)
    parser.add_argument(
        "--coalesce-camera-frames",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="decode only the latest queued frame per camera for current-frame checkpoints (default)",
    )
    parser.add_argument(
        "--timing-log-interval-s",
        type=float,
        default=5.0,
        help=(
            "sample detailed policy timings and log adapter timings every N seconds; "
            "0 disables profiling/logs, while basic dashboard timings remain enabled"
        ),
    )
    parser.add_argument("--state-timeout-s", type=float, default=1.5)
    parser.add_argument(
        "--rtc-mode",
        choices=RTC_MODES,
        default="auto",
        help=(
            "deployment mode: auto selects training-time for checkpoints with "
            "use_training_time_rtc=true and bare otherwise; off disables RTC; "
            "training-time requires matching checkpoint metadata; bare forces runtime RTC"
        ),
    )
    parser.add_argument(
        "--rtc-overlap-frames",
        type=int,
        default=DEFAULT_RTC_OVERLAP_FRAMES,
        help="number of previous normalized action frames used for RTC inpainting",
    )
    parser.add_argument(
        "--rtc-frozen-mode",
        choices=("adaptive", "fixed"),
        default="adaptive",
        help="adaptive uses rolling median latency capped at 8 frames; fixed uses --rtc-frozen-frames",
    )
    parser.add_argument(
        "--rtc-frozen-frames",
        type=int,
        default=DEFAULT_RTC_FROZEN_FRAMES,
        help="fixed frozen prefix or adaptive cold-start estimate (0-8 frames)",
    )
    parser.add_argument(
        "--rtc-delay-window",
        type=int,
        default=DEFAULT_RTC_DELAY_WINDOW,
        help="number of successful inference-to-publish durations in the rolling median",
    )
    parser.add_argument(
        "--rtc-ramp-rate",
        type=float,
        default=DEFAULT_RTC_RAMP_RATE,
        help="exponential RTC denoising ramp rate for the non-frozen overlap",
    )
    parser.add_argument(
        "--disable-rtc",
        action="store_true",
        help="compatibility alias that forces --rtc-mode off",
    )
    parser.add_argument(
        "--require-hand-feedback",
        action="store_true",
        help="wait for all checkpoint-declared hand feedback streams before inference",
    )
    args = parser.parse_args()
    if args.disable_rtc:
        args.rtc_mode = "off"
    if not 0 <= args.web_port <= 65535:
        parser.error("--web-port must be in [0, 65535]")
    if not 1 <= args.web_control_port <= 65535:
        parser.error("--web-control-port must be in [1, 65535]")
    if not math.isfinite(args.inference_hz) or args.inference_hz < 0.0:
        parser.error("--inference-hz must be finite and non-negative; 0 disables the cap")
    if not math.isfinite(args.timing_log_interval_s) or args.timing_log_interval_s < 0.0:
        parser.error("--timing-log-interval-s must be finite and non-negative")
    if args.rtc_mode != "off":
        if not 0 <= args.rtc_frozen_frames <= MAX_RTC_FROZEN_FRAMES:
            parser.error("--rtc-frozen-frames must be in [0, 8]")
        if not 1 <= args.rtc_overlap_frames < ACTION_HORIZON:
            parser.error("--rtc-overlap-frames must be in [1, 39]")
        if args.rtc_frozen_mode == "fixed" and args.rtc_frozen_frames >= args.rtc_overlap_frames:
            parser.error("RTC requires 0 <= rtc-frozen-frames < rtc-overlap-frames < 40")
        if args.rtc_ramp_rate <= 0.0:
            parser.error("--rtc-ramp-rate must be positive")
    if args.rtc_delay_window < 1:
        parser.error("--rtc-delay-window must be positive")
    if args.opencv_threads < 0:
        parser.error("--opencv-threads must be non-negative")
    cv2.setNumThreads(args.opencv_threads)
    adapter = Adapter(args)
    signal.signal(signal.SIGINT, lambda *_: setattr(adapter, "stop", True))
    signal.signal(signal.SIGTERM, lambda *_: setattr(adapter, "stop", True))
    adapter.run()


if __name__ == "__main__":
    main()
