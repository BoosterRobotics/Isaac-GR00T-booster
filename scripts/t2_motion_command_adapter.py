#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic adapters for the GR00T T2 policy and persisted EQD controller.

GR00T predicts 40 reference frames. Each frame contains 31 joint positions,
a canonical root orientation in the controller's 6D matrix layout, and an
auxiliary root position trajectory. Joint velocities are reconstructed from
the predicted position sequence. The policy receives
six high-level proprioceptive frames sampled from a 51-frame 50 Hz ring buffer.
The EQD controller still receives its unchanged ten-frame 990D low-level
history and 680D motion command.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from t2_booster_contract import CONTROL_JOINT_NAMES, DEFAULT_JOINT_POS, POLICY_JOINT_NAMES


FUTURE_COMMAND_FRAMES = 10
MOTION_COMMAND_DIM = 680
PROPRIO_DIM = 99
ROBOT_STATE_HISTORY = 10
ROBOT_STATE_DIM = 990
MOTION_REFERENCE_DIM = 68
GR00T_STATE_DIM = 71
GR00T_STATE_HISTORY = 6
GR00T_STATE_HISTORY_STRIDE = 10
GR00T_STATE_BUFFER_LENGTH = 51
MOTION_REFERENCE_HZ = 50.0

CONTROL_TO_POLICY = np.asarray(
    [CONTROL_JOINT_NAMES.index(name) for name in POLICY_JOINT_NAMES], dtype=np.int64
)
POLICY_TO_CONTROL = np.asarray(
    [POLICY_JOINT_NAMES.index(name) for name in CONTROL_JOINT_NAMES], dtype=np.int64
)
DEFAULT_JOINT_POS_CONTROL = np.asarray(DEFAULT_JOINT_POS, dtype=np.float32)
CONTROL_CONTRACT_METADATA_KEY = "booster.t2_eqd.control_contract.v2"
CONTROL_CONTRACT_SCHEMA_VERSION = 2


def _contract_array(payload: dict[str, Any], key: str, size: int) -> np.ndarray:
    if key not in payload:
        raise ValueError(f"T2 ONNX control contract is missing {key!r}")
    values = np.asarray(payload[key], dtype=np.float32)
    if values.shape != (size,) or not np.all(np.isfinite(values)):
        raise ValueError(
            f"T2 ONNX control contract {key!r} must contain {size} finite values, "
            f"got shape {values.shape}"
        )
    return values


@dataclass(frozen=True)
class T2EqdControlContract:
    """Strict controller and MuJoCo plant contract embedded in the ONNX."""

    schema_version: int
    task_name: str
    control_joint_names: tuple[str, ...]
    policy_joint_names: tuple[str, ...]
    default_joint_pos_control: np.ndarray
    joint_position_limit_lower: np.ndarray
    joint_position_limit_upper: np.ndarray
    stiffness: np.ndarray
    damping: np.ndarray
    effort_limit: np.ndarray
    residual_action_scale_control: np.ndarray
    residual_action_clip: float
    residual_action_scale_factor: float
    action_offset_source: str
    base_angular_velocity_source: str
    torque_limit_model: str
    control_frequency_hz: float
    physics_timestep_s: float
    physics_substeps: int
    initial_root_position: np.ndarray
    disable_self_collision: bool
    mjcf_sha256: str
    source_onnx_sha256: str
    metadata_sha256: str

    @classmethod
    def from_custom_metadata(cls, metadata: dict[str, str]) -> T2EqdControlContract:
        raw = metadata.get(CONTROL_CONTRACT_METADATA_KEY)
        if raw is None:
            raise ValueError(
                f"Controller ONNX is missing required metadata {CONTROL_CONTRACT_METADATA_KEY!r}"
            )
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ValueError("T2 ONNX control contract is not valid JSON") from error
        if not isinstance(payload, dict):
            raise ValueError("T2 ONNX control contract must be a JSON object")

        schema_version = payload.get("schema_version")
        if schema_version != CONTROL_CONTRACT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported T2 ONNX control contract schema {schema_version!r}; "
                f"expected {CONTROL_CONTRACT_SCHEMA_VERSION}"
            )
        task_name = payload.get("task_name")
        if task_name != "t2_eqds":
            raise ValueError(f"Expected t2_eqds ONNX control contract, got {task_name!r}")

        control_joint_names = tuple(payload.get("control_joint_names", ()))
        policy_joint_names = tuple(payload.get("policy_joint_names", ()))
        if control_joint_names != CONTROL_JOINT_NAMES:
            raise ValueError("T2 ONNX control joint order does not match the MJCF runtime contract")
        if policy_joint_names != POLICY_JOINT_NAMES:
            raise ValueError("T2 ONNX policy joint order does not match the EQD output contract")

        joint_count = len(CONTROL_JOINT_NAMES)
        default_joint_pos = _contract_array(payload, "default_joint_pos_control", joint_count)
        joint_limit_lower = _contract_array(payload, "joint_position_limit_lower", joint_count)
        joint_limit_upper = _contract_array(payload, "joint_position_limit_upper", joint_count)
        stiffness = _contract_array(payload, "stiffness", joint_count)
        damping = _contract_array(payload, "damping", joint_count)
        effort_limit = _contract_array(payload, "effort_limit", joint_count)
        action_scale = _contract_array(payload, "residual_action_scale_control", joint_count)
        initial_root_position = _contract_array(payload, "initial_root_position", 3)
        if np.any(joint_limit_lower >= joint_limit_upper):
            raise ValueError("T2 ONNX joint position limits are invalid")
        if np.any(default_joint_pos < joint_limit_lower) or np.any(
            default_joint_pos > joint_limit_upper
        ):
            raise ValueError("T2 ONNX default joint positions exceed the declared limits")
        if np.any(stiffness <= 0.0) or np.any(damping < 0.0) or np.any(effort_limit <= 0.0):
            raise ValueError("T2 ONNX kp/kd/effort values must be positive (kd may be zero)")

        try:
            residual_clip = float(payload["residual_action_clip"])
            scale_factor = float(payload["residual_action_scale_factor"])
            control_frequency_hz = float(payload["control_frequency_hz"])
            physics_timestep_s = float(payload["physics_timestep_s"])
            physics_substeps = int(payload["physics_substeps"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("T2 ONNX control contract has invalid scalar fields") from error
        scalars = np.asarray(
            (residual_clip, scale_factor, control_frequency_hz, physics_timestep_s),
            dtype=np.float64,
        )
        if not np.all(np.isfinite(scalars)) or np.any(scalars <= 0.0) or physics_substeps <= 0:
            raise ValueError("T2 ONNX control contract scalar values must be finite and positive")
        expected_scale = scale_factor * effort_limit / stiffness
        if not np.allclose(action_scale, expected_scale, rtol=1.0e-6, atol=1.0e-7):
            raise ValueError("T2 ONNX residual action scale is inconsistent with effort/kp")
        if not np.isclose(
            1.0 / control_frequency_hz,
            physics_timestep_s * physics_substeps,
            rtol=1.0e-7,
            atol=1.0e-9,
        ):
            raise ValueError("T2 ONNX control and physics frequencies are inconsistent")

        action_offset_source = payload.get("action_offset_source")
        if action_offset_source != "reference_joint_position":
            raise ValueError("T2 ONNX action_offset_source must be 'reference_joint_position'")
        base_angular_velocity_source = payload.get("base_angular_velocity_source")
        if base_angular_velocity_source != "mujoco_free_joint_qvel_3_to_6":
            raise ValueError(
                "T2 ONNX base_angular_velocity_source must be 'mujoco_free_joint_qvel_3_to_6'"
            )
        torque_limit_model = payload.get("torque_limit_model")
        if torque_limit_model != "constant_effort":
            raise ValueError("T2 ONNX torque_limit_model must be 'constant_effort'")
        disable_self_collision = payload.get("disable_self_collision")
        if not isinstance(disable_self_collision, bool):
            raise ValueError("T2 ONNX disable_self_collision must be a boolean")
        source_onnx_sha256 = payload.get("provenance", {}).get("source_onnx_sha256")
        if not isinstance(source_onnx_sha256, str) or len(source_onnx_sha256) != 64:
            raise ValueError("T2 ONNX contract is missing its source ONNX SHA-256")
        mjcf_sha256 = payload.get("mjcf_sha256")
        if not isinstance(mjcf_sha256, str) or len(mjcf_sha256) != 64:
            raise ValueError("T2 ONNX contract is missing its MJCF SHA-256")

        return cls(
            schema_version=schema_version,
            task_name=task_name,
            control_joint_names=control_joint_names,
            policy_joint_names=policy_joint_names,
            default_joint_pos_control=default_joint_pos,
            joint_position_limit_lower=joint_limit_lower,
            joint_position_limit_upper=joint_limit_upper,
            stiffness=stiffness,
            damping=damping,
            effort_limit=effort_limit,
            residual_action_scale_control=action_scale,
            residual_action_clip=residual_clip,
            residual_action_scale_factor=scale_factor,
            action_offset_source=action_offset_source,
            base_angular_velocity_source=base_angular_velocity_source,
            torque_limit_model=torque_limit_model,
            control_frequency_hz=control_frequency_hz,
            physics_timestep_s=physics_timestep_s,
            physics_substeps=physics_substeps,
            initial_root_position=initial_root_position,
            disable_self_collision=disable_self_collision,
            mjcf_sha256=mjcf_sha256,
            source_onnx_sha256=source_onnx_sha256,
            metadata_sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        )

    def summary(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task_name": self.task_name,
            "metadata_key": CONTROL_CONTRACT_METADATA_KEY,
            "metadata_sha256": self.metadata_sha256,
            "source_onnx_sha256": self.source_onnx_sha256,
            "mjcf_sha256": self.mjcf_sha256,
            "joint_count": len(self.control_joint_names),
            "kp_min": float(self.stiffness.min()),
            "kp_max": float(self.stiffness.max()),
            "kd_min": float(self.damping.min()),
            "kd_max": float(self.damping.max()),
            "effort_min": float(self.effort_limit.min()),
            "effort_max": float(self.effort_limit.max()),
            "action_scale_min": float(self.residual_action_scale_control.min()),
            "action_scale_max": float(self.residual_action_scale_control.max()),
            "action_clip": self.residual_action_clip,
            "control_frequency_hz": self.control_frequency_hz,
            "physics_timestep_s": self.physics_timestep_s,
            "physics_substeps": self.physics_substeps,
            "base_angular_velocity_source": self.base_angular_velocity_source,
            "torque_limit_model": self.torque_limit_model,
            "disable_self_collision": self.disable_self_collision,
        }


def _float32(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float32)


def normalize_quat_wxyz(quaternion: np.ndarray) -> np.ndarray:
    quaternion = _float32(quaternion)
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if np.any(~np.isfinite(norm)) or np.any(norm <= 1.0e-8):
        raise ValueError("Quaternion contains a zero or non-finite norm")
    return quaternion / norm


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


def yaw_quat_wxyz(quaternion: np.ndarray) -> np.ndarray:
    quaternion = normalize_quat_wxyz(quaternion)
    w, x, y, z = np.moveaxis(quaternion, -1, 0)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    half = yaw * 0.5
    zeros = np.zeros_like(half)
    return np.stack((np.cos(half), zeros, zeros, np.sin(half)), axis=-1).astype(np.float32)


def quaternion_matrix_wxyz(quaternion: np.ndarray) -> np.ndarray:
    quaternion = normalize_quat_wxyz(quaternion)
    w, x, y, z = np.moveaxis(quaternion, -1, 0)
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape(*quaternion.shape[:-1], 3, 3)


def rotation_6d_from_quat_wxyz(quaternion: np.ndarray) -> np.ndarray:
    """Match ``matrix_from_quat(...)[..., :2].reshape(-1)`` exactly."""

    matrix = quaternion_matrix_wxyz(quaternion)
    return matrix[..., :2].reshape(*matrix.shape[:-2], 6).astype(np.float32)


def rotation_matrix_from_6d(rotation_6d: np.ndarray) -> np.ndarray:
    """Project a predicted controller-layout 6D rotation onto SO(3)."""

    rotation_6d = _float32(rotation_6d)
    if rotation_6d.shape[-1] != 6 or not np.all(np.isfinite(rotation_6d)):
        raise ValueError(f"Expected finite [..., 6] root orientation, got {rotation_6d.shape}")
    columns = rotation_6d.reshape(*rotation_6d.shape[:-1], 3, 2)
    first = columns[..., :, 0]
    first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(first_norm <= 1.0e-6):
        raise ValueError("Predicted root orientation has a degenerate first axis")
    first = first / first_norm
    second = columns[..., :, 1]
    second = second - np.sum(first * second, axis=-1, keepdims=True) * first
    second_norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(second_norm <= 1.0e-6):
        raise ValueError("Predicted root orientation has collinear first and second axes")
    second = second / second_norm
    third = np.cross(first, second)
    return np.stack((first, second, third), axis=-1).astype(np.float32)


def align_root_orientation_chunk(
    root_orientation_6d: np.ndarray, anchor_orientation_6d: np.ndarray
) -> np.ndarray:
    """Rigidly align a predicted chunk's first root orientation to an anchor."""

    values = _float32(root_orientation_6d)
    if values.ndim < 2 or values.shape[-1] != 6 or values.shape[-2] < 1:
        raise ValueError(
            f"Expected root orientation chunk shaped [..., T>=1, 6], got {values.shape}"
        )
    root_matrices = rotation_matrix_from_6d(values)
    anchor_matrix = rotation_matrix_from_6d(anchor_orientation_6d)
    alignment = np.matmul(anchor_matrix, root_matrices[..., 0, :, :].swapaxes(-1, -2))
    aligned = np.matmul(alignment[..., None, :, :], root_matrices)
    return aligned[..., :, :2].reshape(values.shape).astype(np.float32)


def quaternion_from_matrix_wxyz(matrix: np.ndarray) -> np.ndarray:
    """Convert one 3x3 rotation matrix to a normalized wxyz quaternion."""

    matrix = _float32(matrix)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"Expected one finite [3, 3] rotation matrix, got {matrix.shape}")
    quaternion = np.empty(4, dtype=np.float32)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        quaternion[0] = 0.25 * scale
        quaternion[1] = (matrix[2, 1] - matrix[1, 2]) / scale
        quaternion[2] = (matrix[0, 2] - matrix[2, 0]) / scale
        quaternion[3] = (matrix[1, 0] - matrix[0, 1]) / scale
    else:
        diagonal = np.diag(matrix)
        index = int(np.argmax(diagonal))
        if index == 0:
            scale = 2.0 * np.sqrt(max(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2], 1.0e-8))
            quaternion[0] = (matrix[2, 1] - matrix[1, 2]) / scale
            quaternion[1] = 0.25 * scale
            quaternion[2] = (matrix[0, 1] + matrix[1, 0]) / scale
            quaternion[3] = (matrix[0, 2] + matrix[2, 0]) / scale
        elif index == 1:
            scale = 2.0 * np.sqrt(max(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2], 1.0e-8))
            quaternion[0] = (matrix[0, 2] - matrix[2, 0]) / scale
            quaternion[1] = (matrix[0, 1] + matrix[1, 0]) / scale
            quaternion[2] = 0.25 * scale
            quaternion[3] = (matrix[1, 2] + matrix[2, 1]) / scale
        else:
            scale = 2.0 * np.sqrt(max(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1], 1.0e-8))
            quaternion[0] = (matrix[1, 0] - matrix[0, 1]) / scale
            quaternion[1] = (matrix[0, 2] + matrix[2, 0]) / scale
            quaternion[2] = (matrix[1, 2] + matrix[2, 1]) / scale
            quaternion[3] = 0.25 * scale
    return normalize_quat_wxyz(quaternion)


def align_quat_to_first_yaw(root_quat_wxyz: np.ndarray) -> np.ndarray:
    root_quat_wxyz = normalize_quat_wxyz(root_quat_wxyz)
    first_yaw_inverse = quat_inverse_wxyz(yaw_quat_wxyz(root_quat_wxyz[0]))
    return quat_multiply_wxyz(
        np.broadcast_to(first_yaw_inverse, root_quat_wxyz.shape), root_quat_wxyz
    )


def make_gr00t_state_row(
    *,
    base_ang_vel: np.ndarray,
    joint_pos_control: np.ndarray,
    joint_vel_control: np.ndarray,
    root_quat_canonical_wxyz: np.ndarray,
    default_joint_pos_control: np.ndarray = DEFAULT_JOINT_POS_CONTROL,
) -> np.ndarray:
    """Build the 71D high-level state row used by T2 pretraining."""

    joint_pos = _float32(joint_pos_control).reshape(-1)[CONTROL_TO_POLICY]
    joint_vel = _float32(joint_vel_control).reshape(-1)[CONTROL_TO_POLICY]
    default_pos = _float32(default_joint_pos_control).reshape(-1)[CONTROL_TO_POLICY]
    root_orientation = rotation_6d_from_quat_wxyz(root_quat_canonical_wxyz).reshape(6)
    row = np.concatenate(
        (joint_pos - default_pos, joint_vel, root_orientation, _float32(base_ang_vel).reshape(3))
    ).astype(np.float32)
    if row.shape != (GR00T_STATE_DIM,) or not np.all(np.isfinite(row)):
        raise ValueError(f"Expected finite 71D T2 state row, got {row.shape}")
    return row


class Gr00tStateHistory:
    """51-frame 50 Hz ring buffer sampled at the policy's 5 Hz offsets."""

    def __init__(self) -> None:
        self._rows = np.zeros((GR00T_STATE_BUFFER_LENGTH, GR00T_STATE_DIM), dtype=np.float32)
        self._filled = False

    def reset(self) -> None:
        self._rows.fill(0.0)
        self._filled = False

    def push(self, row: np.ndarray) -> np.ndarray:
        row = _float32(row).reshape(GR00T_STATE_DIM)
        if not np.all(np.isfinite(row)):
            raise ValueError("T2 state history cannot contain non-finite values")
        if not self._filled:
            self._rows[:] = row
            self._filled = True
        else:
            self._rows[:-1] = self._rows[1:]
            self._rows[-1] = row
        sampled = self._rows[::GR00T_STATE_HISTORY_STRIDE].copy()
        if sampled.shape != (GR00T_STATE_HISTORY, GR00T_STATE_DIM):
            raise AssertionError(f"Unexpected T2 state history shape: {sampled.shape}")
        return sampled


def pack_motion_command(
    reference_joint_pos_policy: np.ndarray,
    reference_joint_vel_policy: np.ndarray,
    reference_root_orientation_6d: np.ndarray,
    robot_root_quat_canonical_wxyz: np.ndarray,
) -> np.ndarray:
    """Build the persisted controller's exact 620 + 60 motion-command layout."""

    joint_pos = _float32(reference_joint_pos_policy)
    joint_vel = _float32(reference_joint_vel_policy)
    root_orientation = _float32(reference_root_orientation_6d)
    expected_joint_shape = (FUTURE_COMMAND_FRAMES, len(POLICY_JOINT_NAMES))
    if joint_pos.shape != expected_joint_shape or joint_vel.shape != expected_joint_shape:
        raise ValueError(
            f"Reference joints must both have shape {expected_joint_shape}; "
            f"got {joint_pos.shape} and {joint_vel.shape}"
        )
    if root_orientation.shape != (FUTURE_COMMAND_FRAMES, 6):
        raise ValueError(
            f"Reference root orientation must have shape {(FUTURE_COMMAND_FRAMES, 6)}, "
            f"got {root_orientation.shape}"
        )
    robot_quat = normalize_quat_wxyz(robot_root_quat_canonical_wxyz)
    if robot_quat.shape != (4,):
        raise ValueError(
            f"Canonical robot root quaternion must have shape (4,), got {robot_quat.shape}"
        )

    reference_matrix = rotation_matrix_from_6d(root_orientation)
    robot_matrix_inverse = quaternion_matrix_wxyz(robot_quat).T
    relative_matrix = np.matmul(robot_matrix_inverse[None], reference_matrix)
    relative_orientation = relative_matrix[..., :2].reshape(-1)
    joint_reference = np.concatenate((joint_pos, joint_vel), axis=-1).reshape(-1)
    command = np.concatenate((joint_reference, relative_orientation)).astype(np.float32)
    if command.shape != (MOTION_COMMAND_DIM,):
        raise AssertionError(f"Expected 680D motion command, got {command.shape}")
    return command


def finite_difference_joint_velocity(
    reference_joint_pos_policy: np.ndarray,
    *,
    fps: float = MOTION_REFERENCE_HZ,
) -> np.ndarray:
    """Recover controller velocity references from a predicted position chunk."""

    joint_pos = _float32(reference_joint_pos_policy)
    if (
        joint_pos.ndim != 2
        or joint_pos.shape[0] < 2
        or joint_pos.shape[1] != len(POLICY_JOINT_NAMES)
    ):
        raise ValueError(f"Expected joint positions shaped [T>=2, 31], got {joint_pos.shape}")
    if fps <= 0 or not np.all(np.isfinite(joint_pos)):
        raise ValueError("Joint positions must be finite and fps must be positive")
    velocity = np.empty_like(joint_pos)
    velocity[0] = (joint_pos[1] - joint_pos[0]) * fps
    velocity[1:] = np.diff(joint_pos, axis=0) * fps
    return velocity


def make_proprio_row(
    projected_gravity: np.ndarray,
    base_ang_vel: np.ndarray,
    joint_pos_control: np.ndarray,
    joint_vel_control: np.ndarray,
    last_action_policy: np.ndarray,
    default_joint_pos_control: np.ndarray = DEFAULT_JOINT_POS_CONTROL,
) -> np.ndarray:
    joint_pos_policy = _float32(joint_pos_control)[CONTROL_TO_POLICY]
    joint_vel_policy = _float32(joint_vel_control)[CONTROL_TO_POLICY]
    default_policy = _float32(default_joint_pos_control)[CONTROL_TO_POLICY]
    row = np.concatenate(
        (
            _float32(projected_gravity).reshape(3),
            _float32(base_ang_vel).reshape(3),
            joint_pos_policy - default_policy,
            joint_vel_policy,
            _float32(last_action_policy).reshape(len(POLICY_JOINT_NAMES)),
        )
    ).astype(np.float32)
    if row.shape != (PROPRIO_DIM,):
        raise AssertionError(f"Expected 99D proprioception, got {row.shape}")
    return row


class TermMajorHistory:
    """Ten controller state rows flattened by observation term, then time."""

    def __init__(self) -> None:
        self._rows = np.zeros((ROBOT_STATE_HISTORY, PROPRIO_DIM), dtype=np.float32)
        self._filled = False

    def reset(self) -> None:
        self._rows.fill(0.0)
        self._filled = False

    def load(self, state: np.ndarray) -> None:
        """Load a persisted 990D term-major history for deterministic replay."""
        state = _float32(state).reshape(ROBOT_STATE_DIM)
        if not np.all(np.isfinite(state)):
            raise ValueError("T2 state history cannot contain non-finite values")
        widths = (3, 3, 31, 31, 31)
        cursor = 0
        terms = []
        for width in widths:
            size = ROBOT_STATE_HISTORY * width
            terms.append(state[cursor : cursor + size].reshape(ROBOT_STATE_HISTORY, width))
            cursor += size
        self._rows = np.concatenate(terms, axis=1).astype(np.float32)
        self._filled = True

    def push(self, row: np.ndarray) -> np.ndarray:
        row = _float32(row).reshape(PROPRIO_DIM)
        if not self._filled:
            self._rows[:] = row
            self._filled = True
        else:
            self._rows[:-1] = self._rows[1:]
            self._rows[-1] = row
        terms = (
            self._rows[:, 0:3],
            self._rows[:, 3:6],
            self._rows[:, 6:37],
            self._rows[:, 37:68],
            self._rows[:, 68:99],
        )
        state = np.concatenate([term.reshape(-1) for term in terms]).astype(np.float32)
        if state.shape != (ROBOT_STATE_DIM,):
            raise AssertionError(f"Expected 990D robot state, got {state.shape}")
        return state

    def value(self) -> np.ndarray:
        """Return the current term-major state without advancing time."""
        if not self._filled:
            raise RuntimeError("T2 state history is empty")
        terms = (
            self._rows[:, 0:3],
            self._rows[:, 3:6],
            self._rows[:, 6:37],
            self._rows[:, 37:68],
            self._rows[:, 68:99],
        )
        return np.concatenate([term.reshape(-1) for term in terms]).astype(np.float32)


@dataclass(frozen=True)
class ControllerOutput:
    absolute_joint_target_control: np.ndarray
    residual_action_policy: np.ndarray
    motion_command: np.ndarray
    robot_state: np.ndarray


class T2EqdOnnxController:
    """Runtime wrapper preserving the supplied EQD ONNX controller contract."""

    def __init__(self, model_path: Path, *, device_id: int | None = None):
        try:
            import onnxruntime as ort
        except ImportError as error:  # pragma: no cover - depends on deployment environment
            raise ImportError("onnxruntime is required for the T2 EQD controller") from error

        model_path = model_path.expanduser().resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"Controller ONNX does not exist: {model_path}")
        available = ort.get_available_providers()
        providers: list[Any] = ["CPUExecutionProvider"]
        if device_id is not None and "CUDAExecutionProvider" in available:
            providers = [
                ("CUDAExecutionProvider", {"device_id": device_id}),
                "CPUExecutionProvider",
            ]
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.control_contract = T2EqdControlContract.from_custom_metadata(
            dict(self.session.get_modelmeta().custom_metadata_map)
        )
        inputs = self.session.get_inputs()
        input_dims = {item.name: item.shape[-1] for item in inputs}
        if len(inputs) != 2 or sorted(input_dims.values()) != [MOTION_COMMAND_DIM, ROBOT_STATE_DIM]:
            raise ValueError(f"Unexpected T2 controller inputs: {input_dims}")
        self.motion_input_name = next(
            name for name, dimension in input_dims.items() if dimension == MOTION_COMMAND_DIM
        )
        self.state_input_name = next(
            name for name, dimension in input_dims.items() if dimension == ROBOT_STATE_DIM
        )
        outputs = self.session.get_outputs()
        output_by_name = {item.name: item for item in outputs}
        policy_output = output_by_name.get("output")
        extra_outputs = set(output_by_name) - {"output", "motion_token"}
        if (
            policy_output is None
            or policy_output.shape[-1] != len(POLICY_JOINT_NAMES)
            or extra_outputs
            or ("motion_token" in output_by_name and output_by_name["motion_token"].shape[-1] != 64)
        ):
            raise ValueError(
                f"Unexpected T2 controller outputs: {[(item.name, item.shape) for item in outputs]}"
            )
        self.output_name = policy_output.name
        self.history = TermMajorHistory()
        self.gr00t_history = Gr00tStateHistory()
        self.last_action_policy = np.zeros(len(POLICY_JOINT_NAMES), dtype=np.float32)
        self.initial_yaw_inverse_wxyz: np.ndarray | None = None
        self.initial_yaw_wxyz: np.ndarray | None = None

    def reset(self, root_quat_wxyz: np.ndarray) -> None:
        root_quat = normalize_quat_wxyz(root_quat_wxyz)
        if root_quat.shape != (4,):
            raise ValueError(f"Root quaternion must have shape (4,), got {root_quat.shape}")
        self.initial_yaw_wxyz = yaw_quat_wxyz(root_quat)
        self.initial_yaw_inverse_wxyz = quat_inverse_wxyz(self.initial_yaw_wxyz)
        self.last_action_policy.fill(0.0)
        self.history.reset()
        self.gr00t_history.reset()

    def canonical_root_quat(self, root_quat_wxyz: np.ndarray) -> np.ndarray:
        if self.initial_yaw_inverse_wxyz is None:
            raise RuntimeError("Controller adapter must be reset before inference")
        return quat_multiply_wxyz(self.initial_yaw_inverse_wxyz, root_quat_wxyz)

    def world_root_quat_from_canonical_orientation(
        self, root_orientation_6d: np.ndarray
    ) -> np.ndarray:
        if self.initial_yaw_wxyz is None:
            raise RuntimeError("Controller adapter must be reset before rendering")
        canonical_matrix = rotation_matrix_from_6d(root_orientation_6d)
        world_matrix = np.matmul(quaternion_matrix_wxyz(self.initial_yaw_wxyz), canonical_matrix)
        return quaternion_from_matrix_wxyz(world_matrix)

    def gr00t_state(
        self,
        *,
        base_ang_vel: np.ndarray,
        joint_pos_control: np.ndarray,
        joint_vel_control: np.ndarray,
        root_quat_wxyz: np.ndarray,
        default_joint_pos_control: np.ndarray | None = None,
    ) -> np.ndarray:
        if default_joint_pos_control is None:
            default_joint_pos_control = self.control_contract.default_joint_pos_control
        return self.gr00t_history.push(
            make_gr00t_state_row(
                base_ang_vel=base_ang_vel,
                joint_pos_control=joint_pos_control,
                joint_vel_control=joint_vel_control,
                root_quat_canonical_wxyz=self.canonical_root_quat(root_quat_wxyz),
                default_joint_pos_control=default_joint_pos_control,
            )
        )

    def infer(
        self,
        *,
        reference_joint_pos_policy: np.ndarray,
        reference_joint_vel_policy: np.ndarray,
        reference_root_orientation_6d: np.ndarray,
        projected_gravity: np.ndarray,
        base_ang_vel: np.ndarray,
        joint_pos_control: np.ndarray,
        joint_vel_control: np.ndarray,
        root_quat_wxyz: np.ndarray,
        default_joint_pos_control: np.ndarray | None = None,
    ) -> ControllerOutput:
        if default_joint_pos_control is None:
            default_joint_pos_control = self.control_contract.default_joint_pos_control
        canonical_root = self.canonical_root_quat(root_quat_wxyz)
        motion_command = pack_motion_command(
            reference_joint_pos_policy,
            reference_joint_vel_policy,
            reference_root_orientation_6d,
            canonical_root,
        )
        proprio = make_proprio_row(
            projected_gravity,
            base_ang_vel,
            joint_pos_control,
            joint_vel_control,
            self.last_action_policy,
            default_joint_pos_control,
        )
        robot_state = self.history.push(proprio)
        feeds = {
            self.motion_input_name: motion_command[None],
            self.state_input_name: robot_state[None],
        }
        residual = np.asarray(
            self.session.run([self.output_name], feeds)[0], dtype=np.float32
        ).reshape(-1)
        if residual.shape != (len(POLICY_JOINT_NAMES),) or not np.all(np.isfinite(residual)):
            raise ValueError(f"Controller returned invalid residual action: {residual.shape}")
        residual = np.clip(
            residual,
            -self.control_contract.residual_action_clip,
            self.control_contract.residual_action_clip,
        )
        reference_control = _float32(reference_joint_pos_policy[0])[POLICY_TO_CONTROL]
        target_control = (
            reference_control
            + residual[POLICY_TO_CONTROL] * self.control_contract.residual_action_scale_control
        )
        self.last_action_policy = residual
        return ControllerOutput(
            absolute_joint_target_control=target_control.astype(np.float32),
            residual_action_policy=residual.astype(np.float32),
            motion_command=motion_command,
            robot_state=robot_state,
        )
