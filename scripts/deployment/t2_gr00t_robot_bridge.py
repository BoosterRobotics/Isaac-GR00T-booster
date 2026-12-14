#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Bridge a remote GR00T policy to the Booster T2 RT reference stream.

This process belongs on the robot computer.  GR00T inference stays on the
server; the bridge consumes real ``/low_state`` messages and publishes one
``ReferenceFrame50HzNs`` per 20 ms to the local EQD task.  It never publishes
``joint_ctrl`` and starts in hold mode, so enabling motion is an explicit
operator action.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import logging
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BOOSTER_ROOT = BUNDLE_ROOT
DEFAULT_CONTROLLER_ONNX = (
    BUNDLE_ROOT
    / "checkpoints"
    / (
        "2026-08-19_21-35-53_t2_f10d1a1_seed-v1-v4-1hs_en-actuator_eqd-w-fsq_16kX8_"
        "exp13-8-2_model_125800_motion_token.onnx"
    )
)
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from t2_eqd_deploy_contract import (  # noqa: E402
    CONTROL_CONTRACT_METADATA_KEY,
    T2EqdDeployContract,
    load_t2_eqd_deploy_contract,
)
from t2_motion_command_adapter import (  # noqa: E402
    Gr00tStateHistory,
    make_gr00t_state_row,
    normalize_quat_wxyz,
    quaternion_from_matrix_wxyz,
    quaternion_matrix_wxyz,
    rotation_matrix_from_6d,
    yaw_quat_wxyz,
)


LOG = logging.getLogger("t2_gr00t_robot_bridge")
CONTROL_HZ = 50.0
STATE_DT = 1.0 / CONTROL_HZ
ACTION_HORIZON = 40
# The robot-side RT consumer keeps a ten-frame future window.  Keep the
# published reference stream ahead of the logical controller time so that this
# consumer does not turn the remote policy into a fixed 200 ms delayed policy.
REFERENCE_LOOKAHEAD_FRAMES = 10
ACTION_KEYS = (
    "motion_joint_pos",
    "motion_joint_vel",
    "motion_root_orientation_6d",
)
DIAGNOSTIC_JOINT_NAMES = (
    "waist_pitch_joint",
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_knee_pitch_joint",
    "right_knee_pitch_joint",
)


@dataclass(frozen=True)
class T2BridgeContract:
    """The subset of the T2 contract needed by the remote-command bridge."""

    control_joint_names: tuple[str, ...]
    policy_joint_names: tuple[str, ...]
    default_joint_pos_control: np.ndarray

    @property
    def policy_to_control(self) -> np.ndarray:
        return np.asarray(
            [self.policy_joint_names.index(name) for name in self.control_joint_names],
            dtype=np.int64,
        )


def _load_bridge_contract(model_path: Path) -> T2EqdDeployContract | T2BridgeContract:
    """Load metadata when present, otherwise use the standard Booster T2 config.

    The raw controller ONNX used by ``scripts/deploy.py --task t2_eqds_rt``
    contains the inference graph but not the optional Isaac-side deployment
    metadata.  The bridge does not execute that controller, so requiring the
    metadata here would incorrectly reject the controller that deploy.py uses.
    """

    try:
        return load_t2_eqd_deploy_contract(model_path)
    except ValueError as error:
        if CONTROL_CONTRACT_METADATA_KEY not in str(error):
            raise

    from booster_deploy.robots.booster import T2_32DOF_CFG

    control_joint_names = tuple(str(name) for name in T2_32DOF_CFG.joint_names)
    policy_joint_names = tuple(str(name) for name in T2_32DOF_CFG.sim_joint_names)
    if len(control_joint_names) != 31 or set(control_joint_names) != set(policy_joint_names):
        raise ValueError("Booster T2 config must define the same 31 control and policy joints")
    LOG.warning(
        "controller ONNX has no %s; bridge uses Booster T2 task joint/default configuration",
        CONTROL_CONTRACT_METADATA_KEY,
    )
    return T2BridgeContract(
        control_joint_names=control_joint_names,
        policy_joint_names=policy_joint_names,
        default_joint_pos_control=np.asarray(T2_32DOF_CFG.default_joint_pos, dtype=np.float32),
    )


@dataclass(frozen=True)
class RobotSnapshot:
    """The minimum state copied from one Booster ``LowState`` message."""

    seq: int
    recv_ns: int
    joint_pos_control: np.ndarray
    reported_joint_vel_control: np.ndarray
    root_position_w: np.ndarray
    root_quat_wxyz: np.ndarray
    reported_base_ang_vel: np.ndarray


@dataclass(frozen=True)
class BridgeConfig:
    policy_host: str
    policy_port: int
    policy_timeout_ms: int
    prompt: str
    state_velocity_source: str
    inference_schedule: str
    inference_hz: float
    rtc_enabled: bool
    rtc_overlap_frames: int
    rtc_frozen_frames: int
    rtc_ramp_rate: float
    publisher_bind: str
    publisher_port: int
    publisher_topic: str
    allow_play: bool

    def __post_init__(self) -> None:
        if self.state_velocity_source not in {"diff", "reported"}:
            raise ValueError("state_velocity_source must be 'diff' or 'reported'")
        if self.inference_schedule not in {"realtime", "fixed_frequency"}:
            raise ValueError("inference_schedule must be 'realtime' or 'fixed_frequency'")
        if not np.isfinite(self.inference_hz) or self.inference_hz <= 0.0:
            raise ValueError("inference_hz must be finite and positive")
        if self.rtc_enabled:
            if not 0 <= self.rtc_frozen_frames < self.rtc_overlap_frames < ACTION_HORIZON:
                raise ValueError("RTC requires frozen < overlap < 40")
            if not np.isfinite(self.rtc_ramp_rate) or self.rtc_ramp_rate <= 0.0:
                raise ValueError("rtc_ramp_rate must be finite and positive")


def _normalize(value: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32).reshape(shape)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains non-finite values")
    return result


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def quat_inverse_wxyz(quaternion: np.ndarray) -> np.ndarray:
    result = normalize_quat_wxyz(quaternion).copy()
    result[..., 1:] *= -1.0
    return result


def quat_multiply_wxyz(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = normalize_quat_wxyz(left)
    right = normalize_quat_wxyz(right)
    lw, lx, ly, lz = np.moveaxis(left, -1, 0)
    rw, rx, ry, rz = np.moveaxis(right, -1, 0)
    return normalize_quat_wxyz(
        np.stack(
            (
                lw * rw - lx * rx - ly * ry - lz * rz,
                lw * rx + lx * rw + ly * rz - lz * ry,
                lw * ry - lx * rz + ly * rw + lz * rx,
                lw * rz + lx * ry - ly * rx + lz * rw,
            ),
            axis=-1,
        )
    )


def rpy_to_quat_wxyz(rpy: np.ndarray) -> np.ndarray:
    """Convert Booster roll/pitch/yaw to the repository's wxyz quaternion."""

    roll, pitch, yaw = _normalize(rpy, (3,), "rpy")
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    return normalize_quat_wxyz(
        np.asarray(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            dtype=np.float32,
        )
    )


def angular_velocity_from_quat_delta(
    previous_wxyz: np.ndarray, current_wxyz: np.ndarray, dt: float = STATE_DT
) -> np.ndarray:
    """Return body-frame angular velocity from a quaternion difference."""

    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt!r}")
    delta = quat_multiply_wxyz(quat_inverse_wxyz(previous_wxyz), current_wxyz)
    if float(delta[0]) < 0.0:
        delta = -delta
    vector = np.asarray(delta[1:], dtype=np.float64)
    vector_norm = float(np.linalg.norm(vector))
    angle = 2.0 * np.arctan2(vector_norm, max(float(delta[0]), 0.0))
    if vector_norm < 1.0e-8 or angle < 1.0e-8:
        return np.zeros(3, dtype=np.float32)
    return (vector / vector_norm * angle / dt).astype(np.float32)


def make_gr00t_observation(
    state_history: np.ndarray, prompt: str
) -> dict[str, dict[str, np.ndarray | list[list[str]]]]:
    """Pack six sampled 71D state rows into the checkpoint's observation schema."""

    rows = np.asarray(state_history, dtype=np.float32)
    if rows.shape != (6, 71) or not np.all(np.isfinite(rows)):
        raise ValueError(f"Expected finite state history [6, 71], got {rows.shape}")
    return {
        "state": {
            "joint_pos": rows[None, :, 0:31],
            "joint_vel": rows[None, :, 31:62],
            "root_orientation_6d": rows[None, :, 62:68],
            "base_ang_vel": rows[None, :, 68:71],
        },
        "language": {"annotation.human.task_description": [[str(prompt)]]},
    }


def action_chunk_to_references(
    action: dict[str, Any],
    *,
    snapshot: RobotSnapshot,
    world_yaw_wxyz: np.ndarray,
    contract: T2EqdDeployContract,
    sample_idx_start: int,
    sample_dt_ns: int = int(round(STATE_DT * 1_000_000_000)),
) -> list[Any]:
    """Anchor a decoded GR00T chunk to the measured pose and make RT frames.

    ``motion_root_position`` is optional for joint/orientation-only motion
    command checkpoints; in that case the root reference is held in place.
    """

    values = {key: np.asarray(action[key], dtype=np.float32) for key in ACTION_KEYS}
    if "motion_root_position" in action:
        values["motion_root_position"] = np.asarray(
            action["motion_root_position"], dtype=np.float32
        )
    for key in ACTION_KEYS:
        if values[key].shape[0] != 1 or values[key].shape[1] != ACTION_HORIZON:
            raise ValueError(f"{key} must have shape [1, 40, D], got {values[key].shape}")
        if not np.all(np.isfinite(values[key])):
            raise ValueError(f"{key} contains non-finite values")
    if "motion_root_position" in values:
        if (
            values["motion_root_position"].shape[0] != 1
            or values["motion_root_position"].shape[1] != ACTION_HORIZON
        ):
            raise ValueError(
                "motion_root_position must have shape [1, 40, D], "
                f"got {values['motion_root_position'].shape}"
            )
        if not np.all(np.isfinite(values["motion_root_position"])):
            raise ValueError("motion_root_position contains non-finite values")
    if values["motion_root_orientation_6d"].shape[-1] != 6:
        raise ValueError("motion_root_orientation_6d must have dimension 6")
    if "motion_root_position" in values and values["motion_root_position"].shape[-1] != 3:
        raise ValueError("motion_root_position must have dimension 3")
    if values["motion_joint_pos"].shape[-1] != 31 or values["motion_joint_vel"].shape[-1] != 31:
        raise ValueError("T2 motion joint actions must have dimension 31")

    # Root position is a local delta from the chunk's first frame. Orientation
    # is absolute in the startup-yaw frame, so restore only that yaw here. In
    # particular, do not replace predicted roll/pitch with the measured pose.
    predicted_matrix = rotation_matrix_from_6d(values["motion_root_orientation_6d"][0])
    anchor_matrix = quaternion_matrix_wxyz(snapshot.root_quat_wxyz)
    world_yaw_matrix = quaternion_matrix_wxyz(world_yaw_wxyz)
    world_matrix = np.matmul(world_yaw_matrix[None], predicted_matrix)
    world_quat = np.stack([quaternion_from_matrix_wxyz(matrix) for matrix in world_matrix])
    if "motion_root_position" in values:
        local_position = values["motion_root_position"][0]
        world_position = (
            snapshot_root_position(snapshot)
            + np.matmul(local_position - local_position[0], anchor_matrix.T)
        ).astype(np.float32)
    else:
        # Motion-command checkpoints may predict joints and orientation only.
        # Keep the EQD root reference at the measured/current root rather than
        # requiring a kinematic root-position output that the checkpoint lacks.
        world_position = np.broadcast_to(
            snapshot_root_position(snapshot), (ACTION_HORIZON, 3)
        ).copy()

    joint_pos_policy = values["motion_joint_pos"][0]
    joint_vel_policy = values["motion_joint_vel"][0]
    joint_pos_control = joint_pos_policy[:, contract.policy_to_control]
    joint_vel_control = joint_vel_policy[:, contract.policy_to_control]

    # Importing booster is intentionally delayed: pure contract/adapter tests
    # must run in the GR00T environment without ROS2 installed.
    from booster_deploy.types.retarget_types import ReferenceFrame50HzNs

    now_ns = int(snapshot.recv_ns)
    return [
        ReferenceFrame50HzNs(
            sample_idx=int(sample_idx_start + index),
            sample_ns=now_ns + index * int(sample_dt_ns),
            body_seq=int(snapshot.seq),
            body_recv_ns=now_ns,
            retarget_done_ns=now_ns,
            robot_name="t2",
            joint_pos=joint_pos_control[index].astype(np.float64),
            joint_vel=joint_vel_control[index].astype(np.float64),
            root_pos=world_position[index].astype(np.float64),
            root_quat=world_quat[index].astype(np.float64),
        )
        for index in range(ACTION_HORIZON)
    ]


def schedule_action_chunk(
    action: dict[str, Any],
    *,
    snapshot: RobotSnapshot,
    world_yaw_wxyz: np.ndarray,
    contract: T2EqdDeployContract,
    desired_start_idx: int,
    first_unsent_idx: int,
    sample_dt_ns: int = int(round(STATE_DT * 1_000_000_000)),
) -> list[Any]:
    """Schedule the still-valid suffix of a remote GR00T action chunk.

    ``desired_start_idx`` is the first logical frame predicted by GR00T.
    Remote inference can finish after that frame has already passed, so the
    expired prefix is discarded while preserving the original root-position
    anchor.  The final valid frame is held when the suffix is shorter than the
    deployment horizon.
    """

    if first_unsent_idx < desired_start_idx:
        raise ValueError(
            f"first_unsent_idx={first_unsent_idx} precedes desired_start_idx={desired_start_idx}"
        )
    offset = min(max(first_unsent_idx - desired_start_idx, 0), ACTION_HORIZON - 1)
    references = action_chunk_to_references(
        action,
        snapshot=snapshot,
        world_yaw_wxyz=world_yaw_wxyz,
        contract=contract,
        sample_idx_start=desired_start_idx,
        sample_dt_ns=sample_dt_ns,
    )
    suffix = references[offset:]
    if not suffix:
        suffix = [references[-1]]
    scheduled: list[Any] = []
    for index in range(ACTION_HORIZON):
        suffix_index = min(index, len(suffix) - 1)
        source = suffix[suffix_index]
        scheduled.append(
            replace(
                source,
                sample_idx=int(first_unsent_idx + index),
                sample_ns=int(source.sample_ns + (index - suffix_index) * int(sample_dt_ns)),
            )
        )
    return scheduled


def snapshot_root_position(snapshot: RobotSnapshot) -> np.ndarray:
    """Return the current root position, kept separate for test fixtures."""

    root_position = getattr(snapshot, "root_position_w", None)
    if root_position is None:
        raise ValueError("RobotSnapshot must provide root_position_w for root anchoring")
    return _normalize(root_position, (3,), "root_position_w")


def _named_joint_values(
    values: np.ndarray, joint_names: tuple[str, ...], names: tuple[str, ...]
) -> dict[str, float]:
    """Expose selected joints by name without hiding the source ordering."""

    array = _normalize(values, (len(joint_names),), "joint values")
    indices = {name: index for index, name in enumerate(joint_names)}
    return {name: float(array[indices[name]]) for name in names if name in indices}


def _snapshot_from_low_state(message: Any, seq: int) -> RobotSnapshot:
    qpos = np.asarray([motor.q for motor in message.motor_state_serial], dtype=np.float32)
    qvel = np.asarray([motor.dq for motor in message.motor_state_serial], dtype=np.float32)
    if qpos.shape != (31,) or qvel.shape != (31,):
        raise ValueError(f"Expected 31 T2 motors, got q={qpos.shape}, dq={qvel.shape}")
    return RobotSnapshot(
        seq=int(seq),
        recv_ns=time.monotonic_ns(),
        joint_pos_control=qpos,
        reported_joint_vel_control=qvel,
        root_position_w=np.zeros(3, dtype=np.float32),
        root_quat_wxyz=rpy_to_quat_wxyz(np.asarray(message.imu_state.rpy, dtype=np.float32)),
        reported_base_ang_vel=_normalize(message.imu_state.gyro, (3,), "imu gyro"),
    )


def make_gr00t_state_row_from_snapshots(
    snapshot: RobotSnapshot,
    previous: RobotSnapshot | None,
    *,
    initial_yaw_inverse: np.ndarray | None,
    state_velocity_source: str,
    default_joint_pos_control: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build one GR00T state row from consecutive robot snapshots.

    The caller supplies consecutive samples from the 50 Hz history grid, not
    consecutive messages from the 500 Hz low-state transport.
    """

    if state_velocity_source not in {"diff", "reported"}:
        raise ValueError(f"Unsupported state velocity source: {state_velocity_source!r}")
    yaw_inverse = (
        quat_inverse_wxyz(yaw_quat_wxyz(snapshot.root_quat_wxyz))
        if initial_yaw_inverse is None
        else normalize_quat_wxyz(initial_yaw_inverse)
    )
    canonical_quat = quat_multiply_wxyz(yaw_inverse, snapshot.root_quat_wxyz)
    if state_velocity_source == "diff":
        if previous is None:
            joint_vel = np.zeros(31, dtype=np.float32)
            base_ang_vel = np.zeros(3, dtype=np.float32)
        else:
            dt = (int(snapshot.recv_ns) - int(previous.recv_ns)) * 1.0e-9
            if not np.isfinite(dt) or dt <= 0.0:
                dt = STATE_DT
            joint_vel = (snapshot.joint_pos_control - previous.joint_pos_control) / dt
            base_ang_vel = angular_velocity_from_quat_delta(
                previous.root_quat_wxyz, snapshot.root_quat_wxyz, dt=dt
            )
    else:
        joint_vel = snapshot.reported_joint_vel_control
        base_ang_vel = snapshot.reported_base_ang_vel
    row = make_gr00t_state_row(
        base_ang_vel=base_ang_vel,
        joint_pos_control=snapshot.joint_pos_control,
        joint_vel_control=joint_vel,
        root_quat_canonical_wxyz=canonical_quat,
        default_joint_pos_control=default_joint_pos_control,
    )
    return row, yaw_inverse


class Gr00tStateHistorySampler:
    """Downsample the 500 Hz robot state stream onto the 50 Hz training grid."""

    def __init__(
        self,
        *,
        state_velocity_source: str,
        default_joint_pos_control: np.ndarray,
        sample_dt_ns: int = int(round(STATE_DT * 1_000_000_000)),
    ) -> None:
        if sample_dt_ns <= 0:
            raise ValueError("sample_dt_ns must be positive")
        self.state_velocity_source = state_velocity_source
        self.default_joint_pos_control = _normalize(
            default_joint_pos_control, (31,), "default_joint_pos_control"
        )
        self.sample_dt_ns = int(sample_dt_ns)
        self.history = Gr00tStateHistory()
        self.reset()

    def reset(self) -> None:
        self.history.reset()
        self.next_sample_ns: int | None = None
        self.previous_snapshot: RobotSnapshot | None = None
        self.latest_snapshot: RobotSnapshot | None = None
        self.latest_history: np.ndarray | None = None
        self.initial_yaw_inverse: np.ndarray | None = None
        self.sample_count = 0

    def push(self, snapshot: RobotSnapshot) -> bool:
        """Accept the latest state only when the next 50 Hz tick is due."""

        now_ns = int(snapshot.recv_ns)
        if self.next_sample_ns is not None and now_ns < self.next_sample_ns:
            return False
        row, yaw_inverse = make_gr00t_state_row_from_snapshots(
            snapshot,
            self.previous_snapshot,
            initial_yaw_inverse=self.initial_yaw_inverse,
            state_velocity_source=self.state_velocity_source,
            default_joint_pos_control=self.default_joint_pos_control,
        )
        self.latest_history = self.history.push(row)
        self.previous_snapshot = snapshot
        self.latest_snapshot = snapshot
        self.initial_yaw_inverse = yaw_inverse
        self.sample_count += 1
        if self.next_sample_ns is None:
            self.next_sample_ns = now_ns + self.sample_dt_ns
        else:
            elapsed_ticks = max(1, (now_ns - self.next_sample_ns) // self.sample_dt_ns + 1)
            self.next_sample_ns += int(elapsed_ticks) * self.sample_dt_ns
        return True


class T2Gr00tRobotBridge:
    """ROS2 subscriber, asynchronous policy client, and 50 Hz RT publisher."""

    def __init__(self, config: BridgeConfig, contract: T2EqdDeployContract, booster_root: Path):
        self.config = config
        self.contract = contract
        self.booster_root = booster_root.expanduser().resolve()
        if not self.booster_root.is_dir():
            raise FileNotFoundError(f"Booster checkout does not exist: {self.booster_root}")
        if str(self.booster_root) not in sys.path:
            sys.path.insert(0, str(self.booster_root))
        from booster_deploy.retargeting.rt_config import RealtimeRetargetZmqConfig
        from booster_deploy.retargeting.rt_zmq import Reference50HzPublisher

        self._publisher = Reference50HzPublisher(
            RealtimeRetargetZmqConfig(
                output_bind=config.publisher_bind,
                output_port=config.publisher_port,
                output_reference_topic=config.publisher_topic,
            )
        )
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._closed = False
        self._wake = threading.Event()
        self._snapshot: RobotSnapshot | None = None
        self._seq = 0
        self._state_sampler = Gr00tStateHistorySampler(
            state_velocity_source=config.state_velocity_source,
            default_joint_pos_control=contract.default_joint_pos_control,
        )
        self._seen_state_seq = -1
        self._plan: dict[int, Any] = {}
        self._publish_idx = 0
        self._next_stream_idx = 0
        self._last_published: Any | None = None
        self._prompt = config.prompt
        self._playing = False
        self._inference_count = 0
        self._last_inference_error: str | None = None
        self._last_latency_ms: float | None = None
        self._normalized_action: np.ndarray | None = None
        self._latest_prediction: dict[str, Any] | None = None
        self._node = None
        self._ros_thread: threading.Thread | None = None
        self._stream_thread: threading.Thread | None = None
        self._planner_thread: threading.Thread | None = None

    def on_low_state(self, message: Any) -> None:
        with self._lock:
            self._seq += 1
            snapshot = _snapshot_from_low_state(message, self._seq)
            # Booster's LowState has no floating-base position.  The EQD
            # reference stream is therefore rooted at the controller's local
            # origin; the controller's own root state remains authoritative.
            self._snapshot = snapshot
            sampled = self._state_sampler.push(snapshot)
        if sampled:
            self._wake.set()

    def set_prompt(self, prompt: str) -> None:
        value = str(prompt).strip()
        if not value:
            raise ValueError("prompt must not be empty")
        with self._lock:
            self._prompt = value
        self._wake.set()

    def set_playing(self, playing: bool) -> None:
        if playing and not self.config.allow_play:
            raise PermissionError("bridge was started without --allow-play")
        with self._lock:
            self._playing = bool(playing)
            if not playing:
                self._plan.clear()
        self._wake.set()

    def reset(self) -> None:
        with self._lock:
            self._state_sampler.reset()
            self._snapshot = None
            self._seen_state_seq = -1
            self._plan.clear()
            self._normalized_action = None
            self._latest_prediction = None
            self._last_published = None
        self._wake.set()

    def status(self) -> dict[str, Any]:
        with self._lock:
            snapshot = self._snapshot
            measured = None
            if snapshot is not None:
                measured = {
                    "seq": snapshot.seq,
                    "recv_ns": snapshot.recv_ns,
                    "joint_pos_control": snapshot.joint_pos_control.copy(),
                    "joint_vel_control": snapshot.reported_joint_vel_control.copy(),
                    "root_position_w": snapshot.root_position_w.copy(),
                    "root_quat_wxyz": snapshot.root_quat_wxyz.copy(),
                    "base_ang_vel": snapshot.reported_base_ang_vel.copy(),
                    "key_joints": _named_joint_values(
                        snapshot.joint_pos_control,
                        self.contract.control_joint_names,
                        DIAGNOSTIC_JOINT_NAMES,
                    ),
                }
            reference_summary = None
            if self._latest_prediction is not None:
                reference = self._latest_prediction["joint_pos_control"]
                reference_summary = {
                    "revision": self._latest_prediction["revision"],
                    "inference_count": self._latest_prediction["inference_count"],
                    "updated_ns": self._latest_prediction["updated_ns"],
                    "sample_idx_start": self._latest_prediction["sample_idx_start"],
                    "horizon": int(reference.shape[0]),
                    "prompt": self._latest_prediction["prompt"],
                    "key_joints": {
                        name: {
                            "first": float(reference[0, index]),
                            "min": float(np.min(reference[:, index])),
                            "max": float(np.max(reference[:, index])),
                        }
                        for name, index in (
                            (name, self.contract.control_joint_names.index(name))
                            for name in DIAGNOSTIC_JOINT_NAMES
                            if name in self.contract.control_joint_names
                        )
                    },
                }
            return {
                "playing": self._playing,
                "prompt": self._prompt,
                "state_seq": None if snapshot is None else snapshot.seq,
                "history_state_seq": (
                    None
                    if self._state_sampler.latest_snapshot is None
                    else self._state_sampler.latest_snapshot.seq
                ),
                "history_ready": self._state_sampler.latest_history is not None,
                "history_sample_count": self._state_sampler.sample_count,
                "publish_idx": self._publish_idx,
                "next_stream_idx": self._next_stream_idx,
                "reference_lookahead_frames": REFERENCE_LOOKAHEAD_FRAMES,
                "planned_frames": len(self._plan),
                "inference_count": self._inference_count,
                "last_inference_error": self._last_inference_error,
                "last_latency_ms": self._last_latency_ms,
                "schedule": self.config.inference_schedule,
                "rtc_enabled": self.config.rtc_enabled,
                "measured": measured,
                "reference_summary": reference_summary,
            }

    def prediction(self) -> dict[str, Any]:
        """Return the latest robot-side state and decoded GR00T reference chunk."""

        with self._lock:
            snapshot = self._snapshot
            latest = self._latest_prediction
            measured = None
            if snapshot is not None:
                measured = {
                    "seq": snapshot.seq,
                    "recv_ns": snapshot.recv_ns,
                    "joint_pos_control": snapshot.joint_pos_control.copy(),
                    "joint_vel_control": snapshot.reported_joint_vel_control.copy(),
                    "root_position_w": snapshot.root_position_w.copy(),
                    "root_quat_wxyz": snapshot.root_quat_wxyz.copy(),
                    "base_ang_vel": snapshot.reported_base_ang_vel.copy(),
                    "key_joints": _named_joint_values(
                        snapshot.joint_pos_control,
                        self.contract.control_joint_names,
                        DIAGNOSTIC_JOINT_NAMES,
                    ),
                }
            reference = None
            if latest is not None:
                reference = {
                    "revision": latest["revision"],
                    "inference_count": latest["inference_count"],
                    "updated_ns": latest["updated_ns"],
                    "sample_idx_start": latest["sample_idx_start"],
                    "prompt": latest["prompt"],
                    "latency_ms": latest["latency_ms"],
                    "joint_pos_control": latest["joint_pos_control"].copy(),
                    "joint_vel_control": latest["joint_vel_control"].copy(),
                    "root_pos": latest["root_pos"].copy(),
                    "root_quat_wxyz": latest["root_quat_wxyz"].copy(),
                }
            state_history = None
            history = None if latest is None else latest.get("state_history")
            if history is None:
                history = self._state_sampler.latest_history
            if history is not None:
                history = history.copy()
                state_history = {
                    "joint_pos": history[:, 0:31],
                    "joint_vel": history[:, 31:62],
                    "root_orientation_6d": history[:, 62:68],
                    "base_ang_vel": history[:, 68:71],
                    "delta_indices": [-50, -40, -30, -20, -10, 0],
                    "source": "latest_inference" if latest is not None else "latest_sample",
                }
            return {
                "status": "ok",
                "prompt": self._prompt,
                "control_joint_names": list(self.contract.control_joint_names),
                "policy_joint_names": list(self.contract.policy_joint_names),
                "measured": measured,
                "state_history": state_history,
                "reference": reference,
            }

    def start(self) -> None:
        self._start_ros()
        self._stream_thread = threading.Thread(
            target=self._stream_loop, name="t2-reference-50hz", daemon=True
        )
        self._planner_thread = threading.Thread(
            target=self._planner_loop, name="t2-gr00t-planner", daemon=True
        )
        self._stream_thread.start()
        self._planner_thread.start()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._stop.set()
        self._wake.set()
        for thread in (self._planner_thread, self._stream_thread, self._ros_thread):
            if thread is not None:
                thread.join(timeout=1.0)
        if self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:
                pass
        try:
            import rclpy

            if rclpy.ok():
                rclpy.shutdown()
        except ImportError:
            pass
        self._publisher.close()

    def _start_ros(self) -> None:
        from booster_interface.msg import LowState
        import rclpy
        from rclpy.executors import SingleThreadedExecutor

        rclpy.init(args=None)
        self._node = rclpy.create_node("t2_gr00t_robot_bridge")
        self._node.create_subscription(LowState, "/low_state", self.on_low_state, 10)
        executor = SingleThreadedExecutor()
        executor.add_node(self._node)

        def spin() -> None:
            while not self._stop.is_set() and rclpy.ok():
                executor.spin_once(timeout_sec=0.1)
            executor.shutdown()

        self._ros_thread = threading.Thread(target=spin, name="t2-low-state", daemon=True)
        self._ros_thread.start()

    def _stream_loop(self) -> None:
        period = STATE_DT
        deadline = time.monotonic()
        while not self._stop.is_set():
            with self._lock:
                snapshot = self._snapshot
                # Keep the indexed RT stream ahead of logical controller time
                # by the consumer's required future window.  The while loop
                # only bursts when a new plan fills a gap; steady state sends
                # one new reference per 20 ms.
                if snapshot is not None:
                    target_idx = self._publish_idx + REFERENCE_LOOKAHEAD_FRAMES + 1
                    while self._next_stream_idx <= target_idx:
                        frame = self._plan.pop(self._next_stream_idx, None)
                        if frame is None:
                            frame = self._hold_frame(snapshot, self._next_stream_idx)
                        self._last_published = frame
                        self._publisher.publish(frame)
                        self._next_stream_idx += 1
                    self._publish_idx += 1
            deadline += period
            time.sleep(max(0.0, deadline - time.monotonic()))

    def _hold_frame(self, snapshot: RobotSnapshot, sample_idx: int) -> Any:
        from booster_deploy.types.retarget_types import ReferenceFrame50HzNs

        now_ns = int(snapshot.recv_ns)
        return ReferenceFrame50HzNs(
            sample_idx=int(sample_idx),
            sample_ns=now_ns,
            body_seq=int(snapshot.seq),
            body_recv_ns=now_ns,
            retarget_done_ns=now_ns,
            robot_name="t2",
            joint_pos=snapshot.joint_pos_control.astype(np.float64),
            joint_vel=np.zeros(31, dtype=np.float64),
            root_pos=np.zeros(3, dtype=np.float64),
            root_quat=snapshot.root_quat_wxyz.astype(np.float64),
        )

    def _planner_loop(self) -> None:
        from t2_policy_client import PolicyClient

        with PolicyClient(
            host=self.config.policy_host,
            port=self.config.policy_port,
            timeout_ms=self.config.policy_timeout_ms,
        ) as client:
            next_fixed = 0.0
            while not self._stop.is_set():
                self._wake.wait(timeout=0.02)
                self._wake.clear()
                with self._lock:
                    snapshot = self._state_sampler.latest_snapshot
                    if snapshot is None or snapshot.seq == self._seen_state_seq:
                        continue
                    sampled = self._state_sampler.latest_history
                    if sampled is None:
                        continue
                    self._seen_state_seq = snapshot.seq
                    inference_base_idx = self._publish_idx
                    initial_yaw_inverse = self._state_sampler.initial_yaw_inverse
                    if initial_yaw_inverse is None:
                        continue
                    world_yaw_wxyz = quat_inverse_wxyz(initial_yaw_inverse)
                    playing = self._playing
                    prompt = self._prompt
                now = time.monotonic()
                if not playing:
                    continue
                if self.config.inference_schedule == "fixed_frequency":
                    if now < next_fixed:
                        continue
                    next_fixed = now + 1.0 / self.config.inference_hz
                try:
                    started = time.perf_counter()
                    options: dict[str, Any] = {}
                    if self.config.rtc_enabled and self._normalized_action is not None:
                        options.update(
                            rtc_previous_normalized_action=self._normalized_action,
                            action_horizon=ACTION_HORIZON,
                            rtc_overlap_steps=self.config.rtc_overlap_frames,
                            rtc_frozen_steps=self.config.rtc_frozen_frames,
                            rtc_ramp_rate=self.config.rtc_ramp_rate,
                            return_normalized_action=True,
                        )
                    elif self.config.rtc_enabled:
                        options["return_normalized_action"] = True
                    action, info = client.get_action(
                        make_gr00t_observation(sampled, prompt), options=options
                    )
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    if self.config.rtc_enabled and "normalized_action" in info:
                        self._normalized_action = np.asarray(
                            info["normalized_action"], dtype=np.float32
                        )
                    with self._lock:
                        current = self._snapshot or snapshot
                        desired_start_idx = inference_base_idx + 1
                        first_unsent_idx = self._next_stream_idx
                        refs = schedule_action_chunk(
                            action,
                            snapshot=current,
                            world_yaw_wxyz=world_yaw_wxyz,
                            contract=self.contract,
                            desired_start_idx=desired_start_idx,
                            first_unsent_idx=first_unsent_idx,
                        )
                        self._plan.update({frame.sample_idx: frame for frame in refs})
                        self._inference_count += 1
                        reference_revision = self._inference_count
                        self._latest_prediction = {
                            "revision": reference_revision,
                            "inference_count": self._inference_count,
                            "updated_ns": time.monotonic_ns(),
                            "sample_idx_start": first_unsent_idx,
                            "prompt": prompt,
                            "latency_ms": latency_ms,
                            "joint_pos_control": np.stack(
                                [np.asarray(frame.joint_pos, dtype=np.float32) for frame in refs]
                            ),
                            "joint_vel_control": np.stack(
                                [np.asarray(frame.joint_vel, dtype=np.float32) for frame in refs]
                            ),
                            "root_pos": np.stack(
                                [np.asarray(frame.root_pos, dtype=np.float32) for frame in refs]
                            ),
                            "root_quat_wxyz": np.stack(
                                [np.asarray(frame.root_quat, dtype=np.float32) for frame in refs]
                            ),
                            "state_history": sampled.copy(),
                        }
                        self._last_latency_ms = latency_ms
                        self._last_inference_error = None
                except Exception as error:  # keep publishing hold on transient server failures
                    LOG.exception("GR00T inference failed")
                    with self._lock:
                        self._last_inference_error = str(error)


class _ControlHandler:
    def __init__(self, bridge: T2Gr00tRobotBridge):
        self.bridge = bridge

    def serve(self, host: str, port: int) -> Any:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        bridge = self.bridge

        class Handler(BaseHTTPRequestHandler):
            def _reply(self, status: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(_jsonable(payload)).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/status":
                    self._reply(200, bridge.status())
                elif self.path == "/prediction":
                    self._reply(200, bridge.prediction())
                else:
                    self._reply(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                try:
                    payload = json.loads(self.rfile.read(length) or b"{}")
                    if self.path == "/prompt":
                        bridge.set_prompt(payload["prompt"])
                    elif self.path == "/play":
                        bridge.set_playing(bool(payload.get("playing", True)))
                    elif self.path == "/reset":
                        bridge.reset()
                    else:
                        self._reply(404, {"error": "not found"})
                        return
                    self._reply(200, bridge.status())
                except (KeyError, TypeError, ValueError, PermissionError) as error:
                    self._reply(400, {"error": str(error)})

            def log_message(self, format: str, *args: Any) -> None:
                LOG.info("control %s", format % args)

        server = ThreadingHTTPServer((host, int(port)), Handler)
        thread = threading.Thread(target=server.serve_forever, name="t2-control-http", daemon=True)
        thread.start()
        return server


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--booster-root",
        type=Path,
        default=DEFAULT_BOOSTER_ROOT,
        help="Bundle root; defaults to the directory containing this script",
    )
    parser.add_argument(
        "--controller-onnx",
        type=Path,
        default=DEFAULT_CONTROLLER_ONNX,
        help=(
            "T2 EQD controller ONNX used for path validation and optional metadata; "
            "raw deploy.py controllers are accepted"
        ),
    )
    parser.add_argument("--policy-host", required=True)
    parser.add_argument("--policy-port", type=int, default=5555)
    parser.add_argument("--policy-timeout-ms", type=int, default=3000)
    parser.add_argument("--prompt", default="walk forward")
    parser.add_argument("--state-velocity-source", choices=("diff", "reported"), default="diff")
    parser.add_argument(
        "--inference-schedule", choices=("fixed_frequency", "realtime"), default="realtime"
    )
    parser.add_argument("--inference-hz", type=float, default=5.0)
    parser.add_argument("--rtc", action="store_true")
    parser.add_argument("--rtc-overlap-frames", type=int, default=8)
    parser.add_argument("--rtc-frozen-frames", type=int, default=2)
    parser.add_argument("--rtc-ramp-rate", type=float, default=1.0)
    parser.add_argument("--publisher-bind", default="127.0.0.1")
    parser.add_argument("--publisher-port", type=int, default=5556)
    parser.add_argument("--publisher-topic", default="retarget_rt.reference_50hz")
    parser.add_argument("--control-host", default="127.0.0.1")
    parser.add_argument("--control-port", type=int, default=8090)
    parser.add_argument("--allow-play", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
    model_path = args.controller_onnx.expanduser().resolve()
    contract = _load_bridge_contract(model_path)
    config = BridgeConfig(
        policy_host=args.policy_host,
        policy_port=args.policy_port,
        policy_timeout_ms=args.policy_timeout_ms,
        prompt=args.prompt,
        state_velocity_source=args.state_velocity_source,
        inference_schedule=args.inference_schedule,
        inference_hz=float(args.inference_hz),
        rtc_enabled=bool(args.rtc),
        rtc_overlap_frames=int(args.rtc_overlap_frames),
        rtc_frozen_frames=int(args.rtc_frozen_frames),
        rtc_ramp_rate=float(args.rtc_ramp_rate),
        publisher_bind=args.publisher_bind,
        publisher_port=int(args.publisher_port),
        publisher_topic=args.publisher_topic,
        allow_play=bool(args.allow_play),
    )
    bridge = T2Gr00tRobotBridge(config, contract, args.booster_root)
    control_server = _ControlHandler(bridge).serve(args.control_host, args.control_port)
    bridge.start()
    LOG.info("bridge ready: %s", json.dumps(_jsonable(bridge.status()), sort_keys=True))

    def stop(_signal: int, _frame: Any) -> None:
        bridge.close()
        control_server.shutdown()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        while not bridge._stop.wait(0.5):
            pass
    finally:
        bridge.close()
        control_server.shutdown()


if __name__ == "__main__":
    main()
