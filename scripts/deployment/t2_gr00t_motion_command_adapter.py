#!/usr/bin/env python3

"""Call the GR00T motion-command policy and publish T2 reference frames.

This adapter runs on the GR00T server.  The robot only sends the existing
``t2_data_bridge_robot.py`` observation stream and runs its normal
``scripts/deploy.py --task t2_eqds_rt`` entry point.
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any

import cv2
from gr00t.policy.server_client import PolicyClient
import numpy as np
import zmq


BOOSTER_ROOT = "/home/ubuntu/projects/booster_deploy-hjw-t2-ufo"
if BOOSTER_ROOT not in sys.path:
    sys.path.insert(0, BOOSTER_ROOT)
SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
REPO_SCRIPTS_DIR = str(Path(SCRIPT_DIR).parent)
if REPO_SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, REPO_SCRIPTS_DIR)

from booster_deploy.inference.gr00t_t2_observation_contract import (  # noqa: E402
    T2Gr00tObservationContract,
    make_t2_gr00t_observation,
    resolve_t2_gr00t_observation_contract,
)
from booster_deploy.retargeting.rt_config import RealtimeRetargetZmqConfig  # noqa: E402
from booster_deploy.retargeting.rt_zmq import Reference50HzPublisher  # noqa: E402
from t2_data_collection_contract import (  # noqa: E402
    HAND_JOINT_NAMES,
    make_state_row,
    yaw_quat_wxyz,
)
from t2_data_protocol import CONTROL_PHASE_ACTIVE, CONTROL_SOURCE_VLA, topic_payload  # noqa: E402
from t2_motion_command_adapter import (  # noqa: E402
    POLICY_TO_CONTROL,
    finite_difference_joint_velocity,
    quat_inverse_wxyz,
    quaternion_from_matrix_wxyz,
    quaternion_matrix_wxyz,
    rotation_matrix_from_6d,
)


STATE_PERIOD_NS = 20_000_000
REFERENCE_HZ = 1_000_000_000 / STATE_PERIOD_NS
ACTION_HORIZON = 40
HAND_DIM = 6
REFERENCE_LOOKAHEAD_FRAMES = 10
STATUS_INTERVAL_S = 2.0


@dataclass(frozen=True)
class RobotSnapshot:
    seq: int
    recv_ns: int
    joint_pos_control: np.ndarray
    reported_joint_vel_control: np.ndarray
    root_position_w: np.ndarray
    root_quat_wxyz: np.ndarray
    reported_base_ang_vel: np.ndarray


def _rpy_to_quat_wxyz(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = _finite(rpy, (3,), "rpy")
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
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


def _quat_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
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


def _action_chunk_to_references(
    action: dict[str, Any],
    *,
    snapshot: RobotSnapshot,
    world_yaw_wxyz: np.ndarray,
    sample_idx_start: int,
    joint_velocity_source: str,
) -> list[Any]:
    values = {
        name: _finite(action.get(name), (1, ACTION_HORIZON, dim), name)
        for name, dim in (
            ("motion_joint_pos", 31),
            ("motion_root_orientation_6d", 6),
            ("hand_left", HAND_DIM),
            ("hand_right", HAND_DIM),
        )
    }
    predicted = rotation_matrix_from_6d(values["motion_root_orientation_6d"][0])
    world = np.matmul(quaternion_matrix_wxyz(world_yaw_wxyz)[None], predicted)
    root_quat = np.stack([quaternion_from_matrix_wxyz(matrix) for matrix in world])
    joint_pos = values["motion_joint_pos"][0][:, POLICY_TO_CONTROL]
    # The checkpoint stores the T2 Revo2 ROS JointState command directly in
    # [0, 1000], so preserve it without the radian retarget mapping.
    hand_left = np.clip(values["hand_left"][0], 0.0, 1000.0)
    hand_right = np.clip(values["hand_right"][0], 0.0, 1000.0)
    if joint_velocity_source == "difference":
        # The checkpoint action window is already sampled at the controller's
        # 50 Hz rate; keep the 40 frames and derive qd over its native 20 ms.
        joint_vel = finite_difference_joint_velocity(
            values["motion_joint_pos"][0], fps=REFERENCE_HZ
        )[..., POLICY_TO_CONTROL]
    elif joint_velocity_source == "model":
        joint_vel = _finite(
            action.get("motion_joint_vel"), (1, ACTION_HORIZON, 31), "motion_joint_vel"
        )[0][:, POLICY_TO_CONTROL]
    else:
        raise ValueError(
            f"joint_velocity_source must be 'difference' or 'model', got {joint_velocity_source!r}"
        )
    from booster_deploy.types.retarget_types import ReferenceFrame50HzNs

    now_ns = int(snapshot.recv_ns)
    return [
        ReferenceFrame50HzNs(
            sample_idx=int(sample_idx_start + index),
            sample_ns=now_ns + index * STATE_PERIOD_NS,
            body_seq=int(snapshot.seq),
            body_recv_ns=now_ns,
            retarget_done_ns=now_ns,
            robot_name="t2",
            joint_pos=joint_pos[index].astype(np.float64),
            joint_vel=joint_vel[index].astype(np.float64),
            root_pos=np.zeros(3, dtype=np.float64),
            root_quat=root_quat[index].astype(np.float64),
            hand_left=hand_left[index].astype(np.float64),
            hand_right=hand_right[index].astype(np.float64),
            control_source=CONTROL_SOURCE_VLA,
            control_phase=CONTROL_PHASE_ACTIVE,
        )
        for index in range(ACTION_HORIZON)
    ]


def _schedule_action_chunk(
    action: dict[str, Any],
    *,
    snapshot: RobotSnapshot,
    world_yaw_wxyz: np.ndarray,
    desired_start_idx: int,
    first_unsent_idx: int,
    joint_velocity_source: str,
) -> list[Any]:
    """Schedule the still-live suffix of a just-completed 40-frame inference.

    Inference latency consumes part of the predicted window.  Preserve the
    chunk's original 50 Hz timeline, drop that expired prefix, and hold its
    final frame only when the next inference has not arrived yet.
    """

    if first_unsent_idx < desired_start_idx:
        raise ValueError(
            f"first_unsent_idx={first_unsent_idx} precedes desired_start_idx={desired_start_idx}"
        )
    references = _action_chunk_to_references(
        action,
        snapshot=snapshot,
        world_yaw_wxyz=world_yaw_wxyz,
        sample_idx_start=desired_start_idx,
        joint_velocity_source=joint_velocity_source,
    )
    offset = min(max(first_unsent_idx - desired_start_idx, 0), ACTION_HORIZON - 1)
    suffix = references[offset:]
    scheduled: list[Any] = []
    for index in range(ACTION_HORIZON):
        suffix_index = min(index, len(suffix) - 1)
        source = suffix[suffix_index]
        scheduled.append(
            replace(
                source,
                sample_idx=int(first_unsent_idx + index),
                sample_ns=int(source.sample_ns + (index - suffix_index) * STATE_PERIOD_NS),
            )
        )
    return scheduled


def _roll_normalized_action(
    normalized_action: np.ndarray,
    *,
    cursor: int,
    overlap_frames: int,
) -> np.ndarray:
    """Move the still-live tail of a previous normalized chunk to its tail."""

    previous = np.asarray(normalized_action, dtype=np.float32)
    if previous.ndim != 3 or previous.shape[0] != 1 or previous.shape[1] != ACTION_HORIZON:
        raise ValueError(f"normalized_action must have shape [1, 40, D], got {previous.shape}")
    overlap = int(overlap_frames)
    if not 1 <= overlap < ACTION_HORIZON:
        raise ValueError(f"overlap_frames must be in [1, 39], got {overlap}")
    source_cursor = min(max(int(cursor), 0), ACTION_HORIZON - 1)
    source = previous[:, source_cursor : source_cursor + overlap]
    if source.shape[1] < overlap:
        source = np.concatenate(
            (source, np.repeat(source[:, -1:], overlap - source.shape[1], axis=1)), axis=1
        )
    rolling = np.zeros_like(previous)
    rolling[:, ACTION_HORIZON - overlap :] = source[:, :overlap]
    return rolling


def _effective_rtc_frozen_frames(
    *,
    configured_frames: int,
    overlap_frames: int,
    previous_drop_frames: int | None,
) -> int:
    """Freeze through the predicted frame where the next chunk becomes usable.

    The adapter publishes references ahead of the controller, so the action
    prefix unavailable at chunk switch is longer than policy inference alone.
    The previous observed drop is the best steady-state estimate.  Adding one
    freezes the switch frame itself, not only the frames before it.
    """

    configured = max(int(configured_frames), 0)
    overlap = int(overlap_frames)
    if overlap <= 1:
        raise ValueError(f"overlap_frames must be greater than 1, got {overlap}")
    if previous_drop_frames is None:
        return min(configured, overlap - 1)
    switch_prefix = max(int(previous_drop_frames), 0) + 1
    return min(max(configured, switch_prefix), overlap - 1)


@dataclass(frozen=True)
class StateFrame:
    seq: int
    received_ns: int
    source_ns: int
    row: np.ndarray
    snapshot: RobotSnapshot


@dataclass(frozen=True)
class CameraFrame:
    image: np.ndarray
    received_ns: int
    robot_received_ns: int
    source_ns: int


@dataclass(frozen=True)
class HandStateFrame:
    seq: int
    received_ns: int
    source_ns: int
    side: str
    position: np.ndarray
    velocity: np.ndarray
    effort: np.ndarray


def _finite(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32).reshape(shape)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains non-finite values")
    return result


def _decode(payload: bytes) -> dict[str, Any]:
    import json

    value = json.loads(payload)
    if not isinstance(value, dict) or value.get("protocol") not in {
        "booster.t2.data.v1",
        "booster.t2.data.v2",
        "booster.t2.data.v3",
    }:
        raise ValueError("unsupported robot observation protocol")
    return value


def _hand_state_frame(value: dict[str, Any]) -> HandStateFrame:
    side = str(value.get("side", "")).strip().lower()
    if side not in HAND_JOINT_NAMES:
        raise ValueError(f"hand state side must be left or right, got {side!r}")
    names = value.get("joint_names")
    expected = HAND_JOINT_NAMES[side]
    if not isinstance(names, list) or len(names) != len(expected):
        raise ValueError(f"{side} hand state packet is missing six joint names")
    if len(set(names)) != len(expected) or set(names) != set(expected):
        raise ValueError(f"{side} hand state joint names do not match configured canonical names")
    order = [names.index(name) for name in expected]
    fields = {
        field: _finite(value.get(field), (len(expected),), f"hand_{side}_{field}")[order]
        for field in ("position", "velocity", "effort")
    }
    now_ns = time.time_ns()
    return HandStateFrame(
        seq=int(value["seq"]),
        received_ns=now_ns,
        source_ns=int(value.get("source_wall_ns", value.get("received_wall_ns", now_ns))),
        side=side,
        **fields,
    )


def _hand_observation_rows(
    contract: T2Gr00tObservationContract,
    histories: dict[str, deque[HandStateFrame]],
    *,
    anchor_ns: int,
    require_hand_feedback: bool = False,
) -> dict[str, np.ndarray] | None:
    """Select hand feedback on the state timeline, falling back to latest.

    Missing sides use zero-filled model inputs by default. Strict mode waits
    for each required side. Once feedback arrives, use the existing alignment
    and cached-sample behavior.
    """

    if not contract.needs_hand_state:
        return {}
    required_sides = {
        "left" if key.startswith("hand_left_") else "right" for key in contract.hand_state_keys
    }
    if require_hand_feedback and any(not histories[side] for side in required_sides):
        return None
    selected: dict[tuple[str, int], HandStateFrame] = {}
    for side in required_sides:
        ordered = list(histories[side])
        if not ordered:
            continue
        latest = ordered[-1]
        for offset in contract.state_delta_indices:
            target_ns = int(anchor_ns + offset * STATE_PERIOD_NS)
            before = [item for item in ordered if item.source_ns <= target_ns]
            selected[(side, offset)] = before[-1] if before else latest
    rows: dict[str, np.ndarray] = {}
    for key in contract.hand_state_keys:
        side = "left" if key.startswith("hand_left_") else "right"
        field = key.removeprefix(f"hand_{side}_")
        if not histories[side]:
            rows[key] = np.zeros((len(contract.state_delta_indices), 6), dtype=np.float32)
            continue
        rows[key] = np.stack(
            [getattr(selected[(side, offset)], field) for offset in contract.state_delta_indices]
        ).astype(np.float32, copy=False)
    return rows


def _state_frame(
    value: dict[str, Any], previous: StateFrame | None, initial_yaw_inverse: np.ndarray | None
) -> tuple[StateFrame, np.ndarray]:
    seq = int(value["seq"])
    received_ns = int(value.get("received_wall_ns", time.time_ns()))
    source_ns = int(value.get("source_wall_ns", received_ns))
    joint_pos = _finite(value.get("joint_pos_control"), (31,), "joint_pos_control")
    joint_vel = _finite(value.get("joint_vel_control"), (31,), "joint_vel_control")
    rpy = _finite(value.get("rpy"), (3,), "rpy")
    gyro = _finite(value.get("gyro"), (3,), "gyro")
    root_quat = _rpy_to_quat_wxyz(rpy)
    if initial_yaw_inverse is None:
        initial_yaw_inverse = quat_inverse_wxyz(yaw_quat_wxyz(root_quat))
    canonical = _quat_multiply(initial_yaw_inverse, root_quat)
    row = make_state_row(
        base_ang_vel=gyro,
        joint_pos_control=joint_pos,
        joint_vel_control=joint_vel,
        root_quat_canonical_wxyz=canonical,
    )
    snapshot = RobotSnapshot(
        seq=seq,
        recv_ns=received_ns,
        joint_pos_control=joint_pos,
        reported_joint_vel_control=joint_vel,
        root_position_w=np.zeros(3, dtype=np.float32),
        root_quat_wxyz=root_quat,
        reported_base_ang_vel=gyro,
    )
    return StateFrame(seq, time.time_ns(), source_ns, row, snapshot), initial_yaw_inverse


def _rgb_from_camera(value: dict[str, Any]) -> np.ndarray:
    encoded = value.get("jpeg")
    if encoded is None:
        encoded = base64.b64decode(value["jpeg_b64"], validate=True)
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("camera JPEG could not be decoded")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _format_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


class Adapter:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.context = zmq.Context()
        self.sub = self.context.socket(zmq.SUB)
        self.sub.setsockopt(zmq.RCVHWM, 128)
        self.sub.connect(args.robot_connect)
        self.sub.subscribe(b"t2.state")
        self.sub.subscribe(b"t2.camera")
        self.sub.subscribe(b"t2.feedback.hand")
        self.publisher = Reference50HzPublisher(
            RealtimeRetargetZmqConfig(
                output_bind=args.reference_bind,
                output_port=args.reference_port,
                output_reference_topic=args.reference_topic,
            )
        )
        self.policy = PolicyClient("127.0.0.1", args.policy_port, timeout_ms=args.policy_timeout_ms)
        self.states: deque[StateFrame] = deque(maxlen=1024)
        self.cameras: deque[CameraFrame] = deque(maxlen=128)
        self.hand_states: dict[str, deque[HandStateFrame]] = {
            "left": deque(maxlen=1024),
            "right": deque(maxlen=1024),
        }
        self.observation_contract: T2Gr00tObservationContract | None = None
        self.observation_contract_error: str | None = None
        self.initial_yaw_inverse: np.ndarray | None = None
        self.plan: dict[int, Any] = {}
        self.publish_idx = 0
        self.next_stream_idx = 0
        self.normalized_action: np.ndarray | None = None
        self.normalized_action_start_idx: int | None = None
        self.last_snapshot: RobotSnapshot | None = None
        self.inference_count = 0
        self.last_inference_latency_ms: float | None = None
        self.last_inference_state_seq: int | None = None
        self.last_inference_error: str | None = None
        self.last_schedule_drop_frames: int | None = None
        self.last_rtc_frozen_frames: int | None = None
        self.published_count = 0
        self.action_chunk_count = 0
        self.next_status_monotonic = time.monotonic() + args.status_interval_s
        self.stop = threading.Event()
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.prompt_control = None
        self.web_server = None
        self.web_state = None
        if getattr(args, "web_port", 0):
            sys.path.insert(0, str(Path(BOOSTER_ROOT) / "scripts"))
            from t2_vla_web_monitor import PromptControl, VLAMonitorServer, VLAWebState

            self.prompt_control = PromptControl(args.prompt)
            self.web_state = VLAWebState(args.robot_connect, action_horizon=ACTION_HORIZON)
            self.web_server = VLAMonitorServer(
                bind=args.web_bind,
                port=args.web_port,
                state=self.web_state,
                title=args.web_title,
                stale_ms=1500.0,
                prompt_control=self.prompt_control,
            )

    def _receive(self) -> None:
        while True:
            try:
                parts = self.sub.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                return
            try:
                topic, payload = topic_payload(parts)
                value = _decode(payload)
                if topic == "t2.state" and value.get("kind") == "state":
                    frame, self.initial_yaw_inverse = _state_frame(
                        value, self.states[-1] if self.states else None, self.initial_yaw_inverse
                    )
                    if not self.states or frame.seq > self.states[-1].seq:
                        self.states.append(frame)
                        self.last_snapshot = frame.snapshot
                        self.wake.set()
                elif topic == "t2.camera" and value.get("kind") == "camera":
                    server_received_ns = time.time_ns()
                    robot_received_ns = int(value.get("received_wall_ns", server_received_ns))
                    source_ns = int(value.get("source_wall_ns", time.time_ns()))
                    self.cameras.append(
                        CameraFrame(
                            image=_rgb_from_camera(value),
                            received_ns=server_received_ns,
                            robot_received_ns=robot_received_ns,
                            source_ns=source_ns,
                        )
                    )
                elif topic == "t2.feedback.hand" and value.get("kind") == "hand_state":
                    frame = _hand_state_frame(value)
                    history = self.hand_states[frame.side]
                    if not history or frame.seq > history[-1].seq:
                        history.append(frame)
            except (KeyError, TypeError, ValueError, base64.binascii.Error) as error:
                print(f"[T2 GR00T] dropped observation: {error}", flush=True)

    def _ensure_observation_contract(self) -> bool:
        if self.observation_contract is not None:
            return True
        try:
            contract = resolve_t2_gr00t_observation_contract(
                self.policy.get_modality_config(), allow_eg2=False
            )
        except Exception as error:
            message = str(error)
            if message != self.observation_contract_error:
                print(
                    f"[T2 GR00T] waiting for compatible policy modality config: {message}",
                    flush=True,
                )
            self.observation_contract_error = message
            return False
        self.observation_contract = contract
        self.observation_contract_error = None
        print(
            "[T2 GR00T] observation contract "
            f"state={contract.state_delta_indices} video={contract.video_delta_indices} "
            f"language={contract.language_delta_indices}",
            flush=True,
        )
        return True

    def _latest_observation(self) -> tuple[dict[str, Any], StateFrame] | None:
        if not self.states or not self._ensure_observation_contract():
            return None
        assert self.observation_contract is not None
        contract = self.observation_contract
        if contract.needs_video and not self.cameras:
            return None
        ordered = list(self.states)
        latest_camera = self.cameras[-1] if self.cameras else None
        anchor_ns = latest_camera.source_ns if latest_camera is not None else ordered[-1].source_ns
        prior = [item for item in ordered if item.source_ns <= anchor_ns]
        latest = prior[-1] if prior else ordered[-1]
        rows = []
        for offset in contract.state_delta_indices:
            target_ns = latest.source_ns + offset * STATE_PERIOD_NS
            before = [item for item in ordered if item.source_ns <= target_ns]
            rows.append((before[-1] if before else ordered[0]).row)
        hand_state_rows = _hand_observation_rows(
            contract,
            self.hand_states,
            anchor_ns=latest.source_ns,
            require_hand_feedback=getattr(self.args, "require_hand_feedback", False),
        )
        missing_hands = tuple(
            sorted(
                {
                    "left" if key.startswith("hand_left_") else "right"
                    for key in contract.hand_state_keys
                    if not self.hand_states["left" if key.startswith("hand_left_") else "right"]
                }
            )
        )
        if missing_hands != getattr(self, "_missing_hand_feedback", None):
            self._missing_hand_feedback = missing_hands
            if missing_hands:
                mode = (
                    "waiting (strict mode)"
                    if getattr(self.args, "require_hand_feedback", False)
                    else "using zero-filled input; inference continues"
                )
                print(
                    f"[T2 GR00T] missing hand feedback: {', '.join(missing_hands)}; {mode}",
                    flush=True,
                )
            elif contract.needs_hand_state:
                print("[T2 GR00T] both hand feedback streams available", flush=True)
        if hand_state_rows is None:
            return None
        if time.time_ns() - latest.received_ns > int(self.args.state_timeout_s * 1e9):
            return None
        video_rows = None
        if contract.needs_video:
            assert latest_camera is not None
            if time.time_ns() - latest_camera.received_ns > int(self.args.camera_timeout_s * 1e9):
                return None
            cameras = list(self.cameras)
            selected_images = []
            for offset in contract.video_delta_indices:
                target_ns = latest.source_ns + offset * STATE_PERIOD_NS
                before = [item for item in cameras if item.source_ns <= target_ns]
                selected_images.append((before[-1] if before else cameras[0]).image)
            video_rows = np.stack(selected_images, axis=0)
        return make_t2_gr00t_observation(
            contract,
            np.stack(rows, axis=0),
            self.args.prompt,
            video_rows=video_rows,
            hand_state_rows=hand_state_rows,
        ), latest

    def _plan_action(
        self,
        action: dict[str, Any],
        state: StateFrame,
        *,
        desired_start_idx: int,
    ) -> int:
        if self.initial_yaw_inverse is None:
            return 0
        with self.lock:
            first_unsent_idx = self.next_stream_idx
            snapshot = self.last_snapshot or state.snapshot
            refs = _schedule_action_chunk(
                action,
                snapshot=snapshot,
                world_yaw_wxyz=quat_inverse_wxyz(self.initial_yaw_inverse),
                desired_start_idx=desired_start_idx,
                first_unsent_idx=first_unsent_idx,
                joint_velocity_source=self.args.joint_velocity_source,
            )
            self.action_chunk_count += 1
            schedule_delay = max(first_unsent_idx - desired_start_idx, 0)
            first_action_frame = min(schedule_delay, ACTION_HORIZON - 1)
            refs = [
                replace(
                    frame,
                    action_chunk_id=self.action_chunk_count,
                    action_chunk_frame_idx=min(
                        first_action_frame + index,
                        ACTION_HORIZON - 1,
                    ),
                    action_chunk_dropped_frames=schedule_delay,
                )
                for index, frame in enumerate(refs)
            ]
            self.plan.update({frame.sample_idx: frame for frame in refs})
        return max(first_unsent_idx - desired_start_idx, 0)

    def _status_line_locked(self, now_ns: int) -> str:
        latest = self.states[-1] if self.states else None
        state_age_ms = None if latest is None else (now_ns - latest.received_ns) / 1.0e6
        state_transport_ms = (
            None if latest is None else (latest.received_ns - latest.snapshot.recv_ns) / 1.0e6
        )
        state_source_ms = (
            None if latest is None else (latest.snapshot.recv_ns - latest.source_ns) / 1.0e6
        )
        camera_age_ms = camera_transport_ms = camera_source_ms = None
        if self.cameras:
            camera = self.cameras[-1]
            camera_age_ms = (now_ns - camera.received_ns) / 1.0e6
            camera_transport_ms = (camera.received_ns - camera.robot_received_ns) / 1.0e6
            camera_source_ms = (camera.robot_received_ns - camera.source_ns) / 1.0e6
        error = self.last_inference_error or self.observation_contract_error or "none"
        return (
            "[T2 GR00T] status "
            f"state_seq={latest.seq if latest else 'n/a'} "
            f"state_age_ms={_format_ms(state_age_ms)} "
            f"state_transport_ms={_format_ms(state_transport_ms)} "
            f"state_source_ms={_format_ms(state_source_ms)} "
            f"camera_age_ms={_format_ms(camera_age_ms)} "
            f"camera_transport_ms={_format_ms(camera_transport_ms)} "
            f"camera_source_ms={_format_ms(camera_source_ms)} "
            f"inferences={self.inference_count} "
            f"last_infer_ms={_format_ms(self.last_inference_latency_ms)} "
            f"infer_seq={self.last_inference_state_seq if self.last_inference_state_seq is not None else 'n/a'} "
            f"dropped_frames={self.last_schedule_drop_frames if self.last_schedule_drop_frames is not None else 'n/a'} "
            f"rtc_frozen={self.last_rtc_frozen_frames if self.last_rtc_frozen_frames is not None else 'n/a'} "
            f"plan={len(self.plan)} stream_idx={self.next_stream_idx} published={self.published_count} "
            "hand=direct_0_1000 "
            f"error={error}"
        )

    def _planner_loop(self) -> None:
        next_inference = 0.0
        last_seq = -1
        with self.policy:
            while not self.stop.is_set():
                self._receive()
                if self.prompt_control is not None:
                    requested = self.prompt_control.snapshot()["requested"]
                    if requested != self.args.prompt:
                        self.args.prompt = requested
                        with self.lock:
                            self.normalized_action = None
                            self.normalized_action_start_idx = None
                            self.last_schedule_drop_frames = None
                item = self._latest_observation()
                now = time.monotonic()
                realtime = self.args.inference_schedule == "realtime_chunking"
                if (
                    item is not None
                    and (realtime or now >= next_inference)
                    and item[1].seq != last_seq
                ):
                    observation, state = item
                    last_seq = state.seq
                    next_inference = now + 1.0 / self.args.inference_hz
                    try:
                        with self.lock:
                            inference_base_idx = self.publish_idx
                            previous_normalized_action = self.normalized_action
                            previous_start_idx = self.normalized_action_start_idx
                            previous_drop_frames = self.last_schedule_drop_frames
                        options: dict[str, Any] = {}
                        rtc_frozen_frames: int | None = None
                        if realtime:
                            options["return_normalized_action"] = True
                        if realtime and previous_normalized_action is not None:
                            if previous_start_idx is None:
                                raise RuntimeError("missing normalized action start index")
                            rtc_frozen_frames = _effective_rtc_frozen_frames(
                                configured_frames=self.args.rtc_frozen_frames,
                                overlap_frames=self.args.rtc_overlap_frames,
                                previous_drop_frames=previous_drop_frames,
                            )
                            options.update(
                                rtc_previous_normalized_action=_roll_normalized_action(
                                    previous_normalized_action,
                                    cursor=inference_base_idx + 1 - previous_start_idx,
                                    overlap_frames=self.args.rtc_overlap_frames,
                                ),
                                action_horizon=ACTION_HORIZON,
                                rtc_overlap_steps=self.args.rtc_overlap_frames,
                                rtc_frozen_steps=rtc_frozen_frames,
                                rtc_ramp_rate=self.args.rtc_ramp_rate,
                            )
                        started_ns = time.perf_counter_ns()
                        action, info = self.policy.get_action(observation, options=options)
                        inference_latency_ms = (time.perf_counter_ns() - started_ns) / 1.0e6
                        if realtime and "normalized_action" in info:
                            self.normalized_action = np.asarray(
                                info["normalized_action"], dtype=np.float32
                            )
                            self.normalized_action_start_idx = inference_base_idx + 1
                        dropped_frames = self._plan_action(
                            action,
                            state,
                            desired_start_idx=inference_base_idx + 1,
                        )
                        with self.lock:
                            self.inference_count += 1
                            self.last_inference_latency_ms = inference_latency_ms
                            self.last_inference_state_seq = state.seq
                            self.last_schedule_drop_frames = dropped_frames
                            self.last_rtc_frozen_frames = rtc_frozen_frames
                            self.last_inference_error = None
                        if self.prompt_control is not None:
                            self.prompt_control.complete(self.args.prompt)
                        if self.web_state is not None:
                            self.web_state.record_vla_inference(inference_latency_ms)
                    except Exception as error:
                        if self.prompt_control is not None:
                            self.prompt_control.complete(self.args.prompt, str(error))
                        with self.lock:
                            self.last_inference_error = str(error)
                        print(f"[T2 GR00T] inference failed: {error}", flush=True)
                self.wake.wait(0.01)
                self.wake.clear()

    def _stream_loop(self) -> None:
        deadline = time.monotonic()
        while not self.stop.is_set():
            status = None
            with self.lock:
                snapshot = self.last_snapshot
                if snapshot is not None:
                    target_idx = self.publish_idx + REFERENCE_LOOKAHEAD_FRAMES + 1
                    while self.next_stream_idx <= target_idx:
                        frame = self.plan.pop(self.next_stream_idx, None)
                        if frame is None:
                            from booster_deploy.types.retarget_types import ReferenceFrame50HzNs

                            frame = ReferenceFrame50HzNs(
                                sample_idx=self.next_stream_idx,
                                sample_ns=snapshot.recv_ns,
                                body_seq=snapshot.seq,
                                body_recv_ns=snapshot.recv_ns,
                                retarget_done_ns=snapshot.recv_ns,
                                robot_name="t2",
                                joint_pos=snapshot.joint_pos_control.astype(np.float64),
                                joint_vel=np.zeros(31, dtype=np.float64),
                                root_pos=np.zeros(3, dtype=np.float64),
                                root_quat=snapshot.root_quat_wxyz.astype(np.float64),
                            )
                        self.publisher.publish(frame)
                        self.published_count += 1
                        self.next_stream_idx += 1
                    self.publish_idx += 1
                    now_monotonic = time.monotonic()
                    if now_monotonic >= self.next_status_monotonic:
                        status = self._status_line_locked(time.time_ns())
                        self.next_status_monotonic = now_monotonic + self.args.status_interval_s
                    else:
                        status = None
            if status is not None:
                print(status, flush=True)
            deadline += 0.02
            time.sleep(max(0.0, deadline - time.monotonic()))

    def run(self) -> None:
        if self.web_server is not None:
            threading.Thread(target=self.web_server.serve_forever, daemon=True).start()
        planner = threading.Thread(target=self._planner_loop, name="t2-gr00t-command", daemon=True)
        streamer = threading.Thread(target=self._stream_loop, name="t2-reference-50hz", daemon=True)
        planner.start()
        streamer.start()
        try:
            while not self.stop.wait(0.5):
                pass
        finally:
            self.stop.set()
            if self.web_server is not None:
                self.web_server.stopping.set()
                self.web_server.httpd.shutdown()
                self.web_state.close()
            planner.join(timeout=1.0)
            streamer.join(timeout=1.0)
            self.publisher.close()
            self.sub.close(0)
            self.context.term()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-connect", required=True)
    parser.add_argument("--policy-port", type=int, default=5555)
    parser.add_argument("--policy-timeout-ms", type=int, default=15000)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--web-port", type=int, default=0, help="live prompt dashboard; 0 disables")
    parser.add_argument("--web-bind", default="0.0.0.0")
    parser.add_argument("--web-title", default="T2 VLA Monitor")
    parser.add_argument(
        "--inference-schedule",
        choices=("realtime_chunking", "fixed_frequency"),
        default="realtime_chunking",
    )
    parser.add_argument("--inference-hz", type=float, default=5.0)
    parser.add_argument("--rtc-overlap-frames", type=int, default=20)
    parser.add_argument(
        "--rtc-frozen-frames",
        type=int,
        default=4,
        help="minimum RTC frozen prefix; runtime extends it through the predicted switch frame",
    )
    parser.add_argument("--rtc-ramp-rate", type=float, default=6.0)
    parser.add_argument(
        "--joint-velocity-source",
        choices=("difference", "model"),
        default="difference",
        help="joint_vel source: 50 Hz position difference (default) or model output",
    )
    parser.add_argument("--camera-timeout-s", type=float, default=2.0)
    parser.add_argument("--state-timeout-s", type=float, default=1.5)
    parser.add_argument(
        "--require-hand-feedback",
        action="store_true",
        help="wait for both required hand streams; default fills missing hand inputs with zeros",
    )
    parser.add_argument("--reference-bind", default="0.0.0.0")
    parser.add_argument("--reference-port", type=int, default=5556)
    parser.add_argument("--reference-topic", default="retarget_rt.reference_50hz")
    parser.add_argument("--status-interval-s", type=float, default=STATUS_INTERVAL_S)
    args = parser.parse_args()
    if not 0 <= args.web_port <= 65535:
        parser.error("--web-port must be in [0, 65535]")
    if args.inference_hz <= 0.0:
        parser.error("--inference-hz must be positive")
    if not 0 <= args.rtc_frozen_frames < args.rtc_overlap_frames < ACTION_HORIZON:
        parser.error("RTC requires 0 <= rtc-frozen-frames < rtc-overlap-frames < 40")
    if args.rtc_ramp_rate <= 0.0:
        parser.error("--rtc-ramp-rate must be positive")
    if args.status_interval_s <= 0.0:
        parser.error("--status-interval-s must be positive")
    adapter = Adapter(args)
    print(
        "[T2 GR00T] motion-command adapter ready: "
        f"obs={args.robot_connect} reference=tcp://{args.reference_bind}:{args.reference_port}/"
        f"{args.reference_topic} schedule={args.inference_schedule} "
        f"joint_velocity={args.joint_velocity_source} status_interval_s={args.status_interval_s:g}",
        flush=True,
    )
    signal.signal(signal.SIGINT, lambda *_: adapter.stop.set())
    signal.signal(signal.SIGTERM, lambda *_: adapter.stop.set())
    adapter.run()


if __name__ == "__main__":
    main()
